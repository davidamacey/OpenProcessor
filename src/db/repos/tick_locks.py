"""The transaction-level advisory lock of a periodic tick (``pg_try_advisory_xact_lock``).

https://www.postgresql.org/docs/current/explicit-locking.html#ADVISORY-LOCKS
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncConnection

# The transaction holds the lock and nothing else while the tick works (model loads of minutes, a project's pass),
# so it sits "idle in transaction" and the role's 60 s idle_in_transaction_session_timeout (src/db/roles.py) ended
# it mid-tick (RR11: op.periodic.model_idle_unload, IdleInTransactionSessionTimeout after three engine loads). The
# bound is raised for this transaction only (set_config is_local); it holds no row lock and no snapshot between
# statements, and a worker killed at its task's time limit closes the connection, which ends the lock.
# https://www.postgresql.org/docs/current/runtime-config-client.html#GUC-IDLE-IN-TRANSACTION-SESSION-TIMEOUT
TICK_IDLE_TIMEOUT: Final = '3600s'
"""The hard time limit of the longest tick (``_DRIFT_TICK`` in ``src/tasks/periodic.py``)."""

_LOCK = text(
    "SELECT set_config('idle_in_transaction_session_timeout', :idle, true), "
    'pg_try_advisory_xact_lock(:class, :obj)'
)


async def try_xact_lock(conn: AsyncConnection, lock_class: int, obj: int) -> bool:
    """``True`` when this transaction took ``(lock_class, obj)``; it is released when it ends. The transaction may
    stay idle up to :data:`TICK_IDLE_TIMEOUT` while the tick works."""
    row = (
        await conn.execute(_LOCK, {'idle': TICK_IDLE_TIMEOUT, 'class': lock_class, 'obj': obj})
    ).one()
    return bool(row[1])

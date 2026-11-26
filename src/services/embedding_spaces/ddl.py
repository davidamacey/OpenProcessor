"""Make the vector tables of a project's spaces, as ``op_vector`` (15a section 6.1).

The only user of the ``op_vector`` pool (:func:`src.db.engine.new_vector_async_engine`). A project
gets its default spaces' tables when it is created; a project made before the record store has none
and its ingest refuses (``project_predates_record``), never a silent create at write time.

Each space's statements run in one transaction (PostgreSQL DDL is transactional), so a crash midway
leaves either the whole table, with its row security, policy and grant, or nothing; a re-run of the
create skips a table that exists and checks it again. The lock the foreign key takes on ``projects``
is waited for in short tries (the role's own ``lock_timeout`` is 0, for the long index builds of a
later lane): :func:`src.db.lock_retry.run_ddl_with_lock_retry` runs each space's transaction with
``SET LOCAL lock_timeout`` and again after a ``lock_not_available``, and names the blockers when it gives up.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.config.database import DatabaseSettings
from src.db import vector_ddl
from src.db.engine import new_vector_async_engine
from src.db.lock_retry import run_ddl_with_lock_retry


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.db.repos.embedding_spaces import SpaceRow

APPLICATION_NAME = 'op-vector-ddl'


class VectorTableError(RuntimeError):
    """A space's table exists without both row-security flags (an owner turned ``FORCE`` off)."""


async def create_space_tables(lock_key: int, spaces: Sequence[SpaceRow]) -> list[str]:
    """Create the table of every space in ``spaces`` that has none and check the row-security flags
    of each; the tables created, in the order made. Refuses a table whose flags are not both on."""
    app_role = DatabaseSettings.from_env().app_user
    engine = new_vector_async_engine(APPLICATION_NAME)
    created: list[str] = []
    try:
        for space in sorted(spaces, key=lambda s: (s.target, s.space_key)):
            table = vector_ddl.qualified_of(lock_key, space)
            make = partial(_make_space_table, lock_key=lock_key, space=space, app_role=app_role)
            if await run_ddl_with_lock_retry(engine, make, what=f'create {table}'):
                created.append(table)
    finally:
        await engine.dispose()
    return created


async def _make_space_table(
    conn: AsyncConnection, lock_key: int, space: SpaceRow, app_role: str
) -> bool:
    """One space inside a transaction the lock retry may run again: it looks before it creates, so
    a try that was rolled back leaves nothing and a try after another process made the table only
    checks it. ``True`` when this call made the table."""
    if await _exists(conn, vector_ddl.qualified_of(lock_key, space)):
        await _require_row_security(conn, lock_key, space)
        await _ensure_size_triggers(conn, lock_key, space)
        return False
    for statement in vector_ddl.create_statements(
        lock_key, space.target, space.space_key, space.dim, app_role=app_role
    ):
        await conn.execute(text(statement))
    await _require_row_security(conn, lock_key, space)
    return True


async def _exists(conn: AsyncConnection, table: str) -> bool:
    found = await conn.execute(text('SELECT to_regclass(:name) IS NOT NULL'), {'name': table})
    return bool(found.scalar_one())


async def _ensure_size_triggers(conn: AsyncConnection, lock_key: int, space: SpaceRow) -> None:
    """Give a table made before the size counters existed its triggers (``CREATE TRIGGER`` locks the
    table, so a table that has them is left alone). Its rows are counted by the next reconcile run."""
    statements = vector_ddl.size_statements(lock_key, space.target, space.space_key)
    table = vector_ddl.qualified_of(lock_key, space)
    held = await conn.execute(
        text(
            'SELECT count(*) FROM pg_trigger WHERE tgrelid = CAST(:name AS regclass) '
            "AND NOT tgisinternal AND tgname LIKE 'size\\_counter\\_%'"
        ),
        {'name': table},
    )
    if statements and held.scalar_one() < len(statements):
        for statement in statements:
            await conn.execute(text(statement))


async def _require_row_security(conn: AsyncConnection, lock_key: int, space: SpaceRow) -> None:
    flags = await conn.execute(
        text(vector_ddl.row_security_flags(lock_key, space.target, space.space_key))
    )
    if flags.scalar_one() is not True:
        msg = (
            f'vector table {vector_ddl.qualified_of(lock_key, space)} does not have row-level '
            'security enabled and forced'
        )
        raise VectorTableError(msg)

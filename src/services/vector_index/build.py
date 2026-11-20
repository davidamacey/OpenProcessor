"""Build, rebuild and retire a space's table index as ``op_vector`` (15a section 6.3).

Each function opens the role's small autocommit pool for the one call and closes it (the pool is
:func:`src.db.engine.new_vector_async_engine`; ``CREATE INDEX CONCURRENTLY`` cannot run inside a
transaction block). The space becomes ``ready`` only after :func:`build_index` returned: it
reads ``pg_index.indisvalid`` and refuses an invalid index, so a build that was killed, cancelled or
failed is never mistaken for a usable one.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from src.db import vector_ddl
from src.db.engine import new_vector_async_engine
from src.services.vector_index import statements


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.domain.embedding_spaces import VectorIndexSpec

APPLICATION_NAME = 'op-vector-index'
DROP_LOCK_TIMEOUT = '5s'
DROP_ATTEMPTS = 5
DROP_PAUSE_S = 2.0


class VectorIndexError(RuntimeError):
    """The index of a space is not usable: the build left it invalid, or it does not exist."""


async def build_index(vector_table: str, spec: VectorIndexSpec) -> None:
    """Drop what an earlier attempt left, build the index concurrently, and refuse an invalid result."""
    engine = new_vector_async_engine(APPLICATION_NAME)
    try:
        async with engine.execution_options(isolation_level='AUTOCOMMIT').connect() as conn:
            await conn.execute(text(statements.drop_index_statement(vector_table)))
            await conn.execute(text(statements.create_index_statement(vector_table, spec)))
            await require_valid(conn, vector_table)
    finally:
        await engine.dispose()


async def drop_index(vector_table: str) -> None:
    """Drop the index (a failed space is truncated and rebuilt from the start)."""
    engine = new_vector_async_engine(APPLICATION_NAME)
    try:
        async with engine.execution_options(isolation_level='AUTOCOMMIT').connect() as conn:
            await conn.execute(text(statements.drop_index_statement(vector_table)))
    finally:
        await engine.dispose()


async def require_valid(conn: AsyncConnection, vector_table: str) -> None:
    """Refuse a table whose index is missing or not valid and ready."""
    row = (await conn.execute(text(statements.index_state_query(vector_table)))).one_or_none()
    if row is None or not (row.indisvalid and row.indisready):
        raise VectorIndexError(f'the index of {vector_table} is missing or invalid')


async def reset_table(vector_table: str) -> None:
    """``failed -> building``: empty the table and drop any index (the fill starts again)."""
    table = statements.checked_table(vector_table)
    engine = new_vector_async_engine(APPLICATION_NAME)
    try:
        async with engine.execution_options(isolation_level='AUTOCOMMIT').connect() as conn:
            await conn.execute(text(statements.drop_index_statement(table)))
            await conn.execute(text(f'TRUNCATE {table}'))  # nosec B608  validated name
    finally:
        await engine.dispose()


async def retire_table(lock_key: int, target: str, space_key: str) -> None:
    """``retiring -> retired``: drop the table in a short transaction with ``SET LOCAL lock_timeout``,
    retried, so the waiting ``ACCESS EXCLUSIVE`` lock never queues readers for long."""
    statement = vector_ddl.drop_statement(lock_key, target, space_key)
    engine = new_vector_async_engine(APPLICATION_NAME)
    try:
        for attempt in range(DROP_ATTEMPTS):
            try:
                async with engine.begin() as conn:
                    await conn.execute(text(f"SET LOCAL lock_timeout = '{DROP_LOCK_TIMEOUT}'"))
                    await conn.execute(text(statement))
                return
            except DBAPIError:
                if attempt == DROP_ATTEMPTS - 1:
                    raise
                await asyncio.sleep(DROP_PAUSE_S)
    finally:
        await engine.dispose()

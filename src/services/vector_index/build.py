"""Build, rebuild and retire a space's table index as ``op_vector`` (15a section 6.3).

Each function opens the role's small autocommit pool for the one call and closes it (the pool is
:func:`src.db.engine.new_vector_async_engine`; ``CREATE INDEX CONCURRENTLY`` cannot run inside a
transaction block). A build makes the new vchordrq index under the staging name beside the live one,
checks it valid, drops the live one and renames the staging one into its place, so a search always has
an index, also while a growing space is resized. The space becomes ``ready`` only after
:func:`build_index` returned: it reads ``pg_index.indisvalid`` and refuses an invalid index, so a build
that was killed, cancelled or failed is never mistaken for a usable one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db import vector_ddl
from src.db.engine import new_vector_async_engine
from src.db.lock_retry import run_ddl_with_lock_retry
from src.db.repos import vector_index_build as repo
from src.db.vector_names import checked_table


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.domain.embedding_spaces import VectorIndexSpec

APPLICATION_NAME = 'op-vector-index'


class VectorIndexError(RuntimeError):
    """The index of a space is not usable: the build left it invalid, or it does not exist."""


async def build_index(vector_table: str, spec: VectorIndexSpec) -> None:
    """Build the index beside the live one, swap it in, and refuse an invalid result."""
    engine = new_vector_async_engine(APPLICATION_NAME)
    try:
        async with engine.execution_options(isolation_level='AUTOCOMMIT').connect() as conn:
            await repo.drop_index(conn, vector_table, staging=True)
            await repo.create_index(conn, vector_table, spec)
            await require_valid(conn, vector_table, staging=True)
            await repo.drop_index(conn, vector_table)
            await repo.rename_staging(conn, vector_table)
            await require_valid(conn, vector_table)
    finally:
        await engine.dispose()


async def require_valid(conn: AsyncConnection, vector_table: str, *, staging: bool = False) -> None:
    """Refuse a table whose (staging) index is missing or not valid and ready."""
    row = await repo.index_state(conn, vector_table, staging=staging)
    if row is None or not (row.indisvalid and row.indisready):
        raise VectorIndexError(f'the index of {vector_table} is missing or invalid')


async def reset_table(vector_table: str) -> None:
    """``failed -> building``: empty the table and drop any index (the fill starts again)."""
    table = checked_table(vector_table)
    engine = new_vector_async_engine(APPLICATION_NAME)
    try:
        async with engine.execution_options(isolation_level='AUTOCOMMIT').connect() as conn:
            await repo.drop_index(conn, table, staging=True)
            await repo.drop_index(conn, table)
            await repo.truncate_table(conn, table)
    finally:
        await engine.dispose()


async def retire_table(lock_key: int, target: str, space_key: str) -> None:
    """``retiring -> retired``: drop the table in a short transaction with ``SET LOCAL lock_timeout``,
    retried on ``lock_not_available`` (:func:`src.db.lock_retry.run_ddl_with_lock_retry`), so the
    waiting ``ACCESS EXCLUSIVE`` lock never queues readers for long."""
    statement = vector_ddl.drop_statement(lock_key, target, space_key)

    async def drop(conn: AsyncConnection) -> None:
        await repo.run_drop_table(conn, statement)

    engine = new_vector_async_engine(APPLICATION_NAME)
    try:
        await run_ddl_with_lock_retry(engine, drop, what=statement)
    finally:
        await engine.dispose()

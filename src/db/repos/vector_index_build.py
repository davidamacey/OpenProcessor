"""The DDL a space's index build, reset and retirement run on an autocommit ``op_vector`` connection.

Every function takes the connection the service opened (``CREATE INDEX CONCURRENTLY`` cannot run
inside a transaction block); the statement text is built by :mod:`src.db.queries.vector_index` from
validated names and settings. The order of the steps, the validity check and the engine's life stay
in :mod:`src.services.vector_index.build`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.queries import vector_index as statements
from src.db.vector_names import checked_table


if TYPE_CHECKING:
    from sqlalchemy.engine import Row
    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.domain.embedding_spaces import VectorIndexSpec


async def drop_index(conn: AsyncConnection, vector_table: str, *, staging: bool = False) -> None:
    await conn.execute(text(statements.drop_index_statement(vector_table, staging=staging)))


async def create_index(conn: AsyncConnection, vector_table: str, spec: VectorIndexSpec) -> None:
    await conn.execute(text(statements.create_index_statement(vector_table, spec)))


async def rename_staging(conn: AsyncConnection, vector_table: str) -> None:
    await conn.execute(text(statements.rename_staging_statement(vector_table)))


async def index_state(
    conn: AsyncConnection, vector_table: str, *, staging: bool = False
) -> Row | None:
    """``(indisvalid, indisready)`` of the table's (staging) index, or ``None`` when absent."""
    query = statements.index_state_query(vector_table, staging=staging)
    return (await conn.execute(text(query))).one_or_none()


async def truncate_table(conn: AsyncConnection, vector_table: str) -> None:
    table = checked_table(vector_table)
    await conn.execute(text(f'TRUNCATE {table}'))  # nosec B608  validated name


async def run_drop_table(conn: AsyncConnection, statement: str) -> None:
    """The retirement's ``DROP TABLE`` statement of :func:`src.db.vector_ddl.drop_statement`."""
    await conn.execute(text(statement))

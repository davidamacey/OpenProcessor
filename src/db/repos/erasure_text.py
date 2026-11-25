"""The erasure runner's step 7: the identity-text tables of a project, emptied a chunk at a time.

Like :mod:`src.db.repos.erasure`, the function takes the caller's session and runs in the guard of the
project's ``erasure_jobs`` row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import column, delete, select, table


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def delete_text_chunk(
    session: AsyncSession, project_id: uuid.UUID, table_name: str, key_column: str, limit: int
) -> int:
    """Delete the first ``limit`` rows of the project in a listed identity-text table, in key order
    (the table's index on ``(project_id, key)``, which the listing chapter adds with the table); the
    rows deleted. The names come from ``catalogue.IDENTITY_TEXT_TABLES``, never from a caller."""
    t = table(table_name, column('project_id'), column(key_column))
    first = (
        select(t.c[key_column])
        .where(t.c.project_id == project_id)
        .order_by(t.c[key_column])
        .limit(limit)
    )
    result = await session.execute(delete(t).where(t.c[key_column].in_(first.scalar_subquery())))
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result

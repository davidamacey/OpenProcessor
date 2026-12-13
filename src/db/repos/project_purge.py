"""The reads and the batched delete behind a project's row purge (``purge_project_rows``).

The foreign keys and the ``project_id`` tables are read from the catalog, so a table a later revision adds is
covered without an edit. The functions take the caller's session; the batch runs inside the caller's
``project_tx`` and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

# The only place the immutability triggers' flag is set (tests/test_project_delete_flag_writers.py).
_DELETE_FLAG = text("SELECT set_config('op.project_delete', :pid, true)")
_FOREIGN_KEYS = text(
    """
    SELECT cl.relname AS child, pl.relname AS parent, c.confdeltype AS on_delete,
      ARRAY(SELECT a.attname FROM unnest(c.conkey) WITH ORDINALITY k(num, ord)
            JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.num
            ORDER BY k.ord) AS child_cols,
      ARRAY(SELECT a.attname FROM unnest(c.confkey) WITH ORDINALITY k(num, ord)
            JOIN pg_attribute a ON a.attrelid = c.confrelid AND a.attnum = k.num
            ORDER BY k.ord) AS parent_cols
    FROM pg_constraint c
    JOIN pg_class cl ON cl.oid = c.conrelid
    JOIN pg_class pl ON pl.oid = c.confrelid
    WHERE c.contype = 'f' AND cl.relnamespace = 'public'::regnamespace
    """
)
_PROJECT_ID_TABLES = text(
    """
    SELECT c.relname FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
    WHERE a.attname = 'project_id' AND NOT a.attisdropped AND c.relkind IN ('r', 'p')
      AND c.relnamespace = 'public'::regnamespace
    """
)


async def foreign_keys(session: AsyncSession) -> list[Any]:
    """``(child, parent, on_delete, child_cols, parent_cols)`` of every foreign key of ``public``."""
    return list((await session.execute(_FOREIGN_KEYS)).all())


async def project_id_tables(session: AsyncSession) -> list[str]:
    """The tables of ``public`` that have a ``project_id`` column."""
    return [r.relname for r in (await session.execute(_PROJECT_ID_TABLES)).all()]


async def delete_batch(
    session: AsyncSession, project_id: uuid.UUID, table: str, predicate: str, rows: int
) -> int:
    """Delete up to ``rows`` rows of the quoted ``table`` that ``predicate`` (over alias ``t``, parameter
    ``:pid``) selects, after setting the flag the immutability triggers honour while the project is ``deleting``;
    the rows deleted."""
    batch = text(
        f'WITH gone AS (DELETE FROM {table} WHERE ctid = ANY(ARRAY('  # nosec B608  names quoted from the catalog, values bound
        f'SELECT t.ctid FROM {table} t WHERE {predicate} LIMIT :n)) RETURNING 1) '
        'SELECT count(*) FROM gone'
    )
    await session.execute(_DELETE_FLAG, {'pid': str(project_id)})
    return int((await session.execute(batch, {'pid': project_id, 'n': rows})).scalar_one())

"""The dashboard's embedding breakdown from the primary item space (15b P3 and P13).

Each item is in exactly one state: ``embedded`` (a row in the space's vector table), else the reason
of its ``vector_gaps`` row (``not_selected`` or ``failed``), else ``deferred`` (nothing tried yet);
the same rules as the ``embedding_state`` filter field. One grouped read over the project's items, or
over the items a filter selects; both tables are probed by their primary key.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.db.vector_names import checked_table


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql


class StateCounts(NamedTuple):
    embedded: int
    not_selected: int
    deferred: int
    failed: int


_SQL = (
    'SELECT '
    'count(*) FILTER (WHERE v.subject_key IS NOT NULL)::bigint, '
    "count(*) FILTER (WHERE v.subject_key IS NULL AND g.reason = 'not_selected')::bigint, "
    'count(*) FILTER (WHERE v.subject_key IS NULL AND g.subject_key IS NULL)::bigint, '
    "count(*) FILTER (WHERE v.subject_key IS NULL AND g.reason = 'failed')::bigint "
    'FROM item_state s '
    'LEFT JOIN {table} v ON v.subject_key = s.item_key '
    'LEFT JOIN vector_gaps g ON g.space_id = :flt_space AND g.subject_key = s.item_key '
    'WHERE s.project_id = :flt_project{where}'
)


async def count_by_state(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    table: str,
    space_id: uuid.UUID,
    where: FilterSql | None,
) -> StateCounts:
    """The items of the project (or those ``where`` selects) per embedding state in one space."""
    clause = f' AND {where.where}' if where is not None and where.where else ''
    params = {
        **(where.params if where is not None else {}),
        'flt_project': project_id,
        'flt_space': space_id,
    }
    statement = _SQL.format(table=checked_table(table), where=clause)
    row = (await session.execute(text(statement), params)).one()  # nosec B608 - table checked, values bound
    return StateCounts(*row)

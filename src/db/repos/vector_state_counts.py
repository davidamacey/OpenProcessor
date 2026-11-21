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


_STATE_COLUMNS = (
    'count(*) FILTER (WHERE t.has_vector IS NOT NULL)::bigint AS embedded, '
    "count(*) FILTER (WHERE t.has_vector IS NULL AND t.gap_reason = 'not_selected')::bigint AS not_selected, "
    'count(*) FILTER (WHERE t.has_vector IS NULL AND t.gap_reason IS NULL)::bigint AS deferred, '
    "count(*) FILTER (WHERE t.has_vector IS NULL AND t.gap_reason = 'failed')::bigint AS failed"
)
# Each item probes the vector table and the gap list by their primary keys through correlated scalar
# subqueries. A left join of the items to the vector table is planned as a scan of the whole vector
# table once most items have a vector; a scalar subquery cannot be turned into a join, so the probe by
# key stays (the same reason the ``embedding_state`` filter uses them).
_FROM = (
    'FROM (SELECT s.detector_class_name, '
    '(SELECT 1 FROM {table} v WHERE v.subject_key = s.item_key) AS has_vector, '
    '(SELECT g.reason FROM vector_gaps g WHERE g.space_id = :flt_space AND g.subject_key = s.item_key) '
    'AS gap_reason '
    'FROM item_state s WHERE s.project_id = :flt_project{where}) t'
)
_SQL = f'SELECT {_STATE_COLUMNS} {_FROM}'
# Items without a detector label group under the empty label; the busiest labels come first and
# one row past the limit says there are more.
_BY_LABEL_SQL = (
    "SELECT coalesce(t.detector_class_name, '') AS label, "
    f'{_STATE_COLUMNS} {_FROM} '
    'GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT :flt_limit'
)


class LabelStateCounts(NamedTuple):
    label: str
    counts: StateCounts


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


async def count_by_label_and_state(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    table: str,
    space_id: uuid.UUID,
    where: FilterSql | None,
    limit: int,
) -> list[LabelStateCounts]:
    """The ``limit`` most numerous detector labels, each with its items per embedding state (the
    rules of :func:`count_by_state`); ``''`` is the group of items the detector gave no label."""
    clause = f' AND {where.where}' if where is not None and where.where else ''
    params = {
        **(where.params if where is not None else {}),
        'flt_project': project_id,
        'flt_space': space_id,
        'flt_limit': limit,
    }
    statement = _BY_LABEL_SQL.format(table=checked_table(table), where=clause)
    rows = (await session.execute(text(statement), params)).all()  # nosec B608 - table checked, values bound
    return [
        LabelStateCounts(r.label, StateCounts(r.embedded, r.not_selected, r.deferred, r.failed))
        for r in rows
    ]

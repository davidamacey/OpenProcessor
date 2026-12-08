"""Items of a filter counted per class or per detector name: the training-cohort summary matrix.

One grouped statement over ``item_state`` per cohort, never one per class (P13). The caller gives
the cohort's conjuncts (over ``item_state s``) and a time budget: a statement that runs over
answers ``None``, so the summary degrades instead of holding a connection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import text

from src.db.queries.totals import rows_in_budget


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql

CountGroup = Literal['class_id', 'detector_class_name']
_COLUMNS: dict[CountGroup, str] = {
    'class_id': 's.class_id',
    'detector_class_name': 's.detector_class_name',
}


def grouped_statement(where: str, group: CountGroup) -> str:
    """The grouped count of the items ``where`` selects (over ``item_state s``; may be empty).
    Binds ``:flt_project`` and ``:cohort_group_limit``."""
    column = _COLUMNS[group]
    conditions = ['s.project_id = :flt_project', f'{column} IS NOT NULL']
    if where:
        conditions.append(where)
    return (
        f'SELECT {column}, count(*)::bigint FROM item_state s '  # nosec B608  column from an allow-list; values are bound
        f'WHERE {" AND ".join(conditions)} GROUP BY {column} '
        'ORDER BY count(*) DESC, 1 LIMIT :cohort_group_limit'
    )


async def grouped_item_counts(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: FilterSql,
    group: CountGroup,
    *,
    limit: int,
    budget_ms: int,
) -> dict[Any, int] | None:
    """``{group value: items}`` for the items ``where`` selects, largest groups first, at most
    ``limit`` groups; ``None`` when the count ran over ``budget_ms``. Items without a value for
    ``group`` are not counted."""
    rows = await rows_in_budget(
        session,
        text(grouped_statement(where.where, group)),
        {**where.params, 'flt_project': project_id, 'cohort_group_limit': limit},
        budget_ms,
    )
    if rows is None:
        return None
    return {row[0]: int(row[1]) for row in rows}

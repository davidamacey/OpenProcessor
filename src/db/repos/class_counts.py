"""Per-class item counts from the summary (15b P3, ``sum_items_now``): one grouped statement over
the project's primary-key range, base rows plus the deltas not yet compacted."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.domain.tallies import NO_CLASS


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql


class ClassCountRow(NamedTuple):
    """The items of one class: all, validated, and the validated ones in the frozen holdout or set
    aside by a person."""

    class_id: int
    total: int
    validated: int
    validated_test_holdout: int
    validated_excluded: int
    holdout: int


CLASS_COUNTS_SQL = text(
    'SELECT class_id, '
    'sum(n)::bigint AS n, '
    'coalesce(sum(n) FILTER (WHERE class_validated), 0)::bigint AS validated, '
    'coalesce(sum(n) FILTER (WHERE class_validated AND holdout), 0)::bigint AS validated_holdout, '
    'coalesce(sum(n) FILTER (WHERE class_validated AND excluded), 0)::bigint AS validated_excluded, '
    'coalesce(sum(n) FILTER (WHERE holdout), 0)::bigint AS holdout '
    'FROM sum_items_now WHERE project_id = :project AND class_id <> :no_class '
    'GROUP BY class_id'
)


FILTERED_CLASS_COUNTS_SQL = (
    'SELECT s.class_id, count(*)::bigint AS n, '
    'count(*) FILTER (WHERE s.class_validated)::bigint AS validated, '
    'count(*) FILTER (WHERE s.class_validated AND s.holdout)::bigint AS validated_holdout, '
    'count(*) FILTER (WHERE s.class_validated AND s.excluded)::bigint AS validated_excluded, '
    'count(*) FILTER (WHERE s.holdout)::bigint AS holdout '
    'FROM item_state s WHERE s.project_id = :flt_project AND s.class_id IS NOT NULL{where} '
    'GROUP BY s.class_id'
)


async def filtered_class_count_rows(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql
) -> list[ClassCountRow]:
    """The same counts over the items ``where`` selects (P13)."""
    clause = f' AND {where.where}' if where.where else ''
    statement = text(FILTERED_CLASS_COUNTS_SQL.format(where=clause))
    result = await session.execute(statement, {**where.params, 'flt_project': project_id})
    return [ClassCountRow(*row) for row in result]


async def class_count_rows(session: AsyncSession, project_id: uuid.UUID) -> list[ClassCountRow]:
    """The counts of every class that has items; a class without items has no row."""
    result = await session.execute(CLASS_COUNTS_SQL, {'project': project_id, 'no_class': NO_CLASS})
    return [ClassCountRow(*row) for row in result]

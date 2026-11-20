"""Per-class item counts from the summary (15b P3, ``sum_items_now``): one grouped statement over
the project's primary-key range, base rows plus the deltas not yet compacted."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.domain.tallies import NO_CLASS


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


class ClassCountRow(NamedTuple):
    """The items of one class: all, validated, and the validated ones in the frozen holdout or set
    aside by a person."""

    class_id: int
    total: int
    validated: int
    validated_test_holdout: int
    validated_excluded: int


CLASS_COUNTS_SQL = text(
    'SELECT class_id, '
    'sum(n)::bigint AS n, '
    'coalesce(sum(n) FILTER (WHERE class_validated), 0)::bigint AS validated, '
    'coalesce(sum(n) FILTER (WHERE class_validated AND holdout), 0)::bigint AS validated_holdout, '
    'coalesce(sum(n) FILTER (WHERE class_validated AND excluded), 0)::bigint AS validated_excluded '
    'FROM sum_items_now WHERE project_id = :project AND class_id <> :no_class '
    'GROUP BY class_id'
)


async def class_count_rows(session: AsyncSession, project_id: uuid.UUID) -> list[ClassCountRow]:
    """The counts of every class that has items; a class without items has no row."""
    result = await session.execute(CLASS_COUNTS_SQL, {'project': project_id, 'no_class': NO_CLASS})
    return [ClassCountRow(*row) for row in result]

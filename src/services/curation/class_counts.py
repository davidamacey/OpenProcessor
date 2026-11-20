"""Per-class item counts from the summary, shared by ``GET /classes`` and ``GET /stats/classes`` so
both serve the same numbers.

Trainable = validated minus the frozen test holdout minus human-excluded items: a frozen holdout
item must never leak into training and an excluded item was deliberately removed from the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.db.repos.class_counts import class_count_rows, filtered_class_count_rows
from src.db.session import project_tx


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql
    from src.db.repos.class_counts import ClassCountRow


@dataclass(frozen=True)
class ClassCounts:
    """Item counts keyed by ``class_id``; a class without items reads 0."""

    count: dict[int, int] = field(default_factory=dict)
    validated: dict[int, int] = field(default_factory=dict)
    validated_test_holdout: dict[int, int] = field(default_factory=dict)
    validated_excluded: dict[int, int] = field(default_factory=dict)
    holdout: dict[int, int] = field(default_factory=dict)

    def trainable(self, class_id: int) -> int:
        return (
            self.validated.get(class_id, 0)
            - self.validated_test_holdout.get(class_id, 0)
            - self.validated_excluded.get(class_id, 0)
        )


def _counts(rows: Sequence[ClassCountRow]) -> ClassCounts:
    return ClassCounts(
        count={r.class_id: r.total for r in rows},
        validated={r.class_id: r.validated for r in rows},
        validated_test_holdout={r.class_id: r.validated_test_holdout for r in rows},
        validated_excluded={r.class_id: r.validated_excluded for r in rows},
        holdout={r.class_id: r.holdout for r in rows},
    )


async def read_class_counts(
    session: AsyncSession, project_id: uuid.UUID, *, where: FilterSql | None = None
) -> ClassCounts:
    """The project's per-class counts: exact from the summary, or over the items ``where``
    selects (one grouped statement either way)."""
    async with project_tx(session, project_id):
        if where is None or not where.where:
            return _counts(await class_count_rows(session, project_id))
        return _counts(await filtered_class_count_rows(session, project_id, where))

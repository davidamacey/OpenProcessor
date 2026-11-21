"""The counts that say whether an export can be made and what it would hold.

The export status, the dataset checklist and the training preflight read the same selection as
the export (:func:`~src.db.repos.export_reads.export_cohort`), so they cannot disagree with it
about what is exportable. With no narrowing the count is the sum of ``sum_items_now`` (its primary
key range, no scan of ``item_state``); a narrowed export counts its cohort up to the guard's cap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.config.region_state import RegionStatus
from src.db.queries.item_filter import set_fields
from src.db.repos.export_reads import count_export_cohort, export_cohort, exportable_clause
from src.domain.list_totals import TOTAL_CAP, Total


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter

# Validated items a person has not set aside. The summary holds no review dismissal, so a
# validated item that was dismissed is counted here: the export itself refuses an empty manifest.
EXPORTABLE_SUMMARY_SQL = text(
    'SELECT coalesce(sum(n), 0)::bigint FROM sum_items_now '
    'WHERE project_id = :project AND class_validated AND NOT excluded'
)
PER_CLASS_SQL = text(
    'SELECT class_id, holdout, sum(n)::bigint FROM sum_items_now '
    'WHERE project_id = :project AND class_validated AND NOT excluded '
    'AND class_id = ANY(CAST(:class_ids AS integer[])) GROUP BY class_id, holdout'
)
PENDING_REGION_SQL = text(
    'SELECT coalesce(sum(n), 0)::bigint FROM sum_region_now '
    'WHERE project_id = :project AND region_status = ANY(CAST(:statuses AS text[]))'
)
PENDING_STATUSES = [
    RegionStatus.PENDING_DETECTION.value,
    RegionStatus.PENDING_VERIFICATION.value,
]
_UNLABELED_ON_EXPORTABLE = (
    'SELECT count(*) FROM (SELECT 1 FROM item_state u '
    'WHERE u.project_id = :project AND u.class_id IS NULL AND NOT u.class_validated '
    'AND NOT u.excluded AND NOT u.holdout AND u.review_dismissed_at IS NULL '
    'AND EXISTS (SELECT 1 FROM item_state v WHERE v.photo_key = u.photo_key '
    'AND v.project_id = :project AND {exportable}) LIMIT :limit) c'
)


def unlabeled_on_exportable_sql() -> str:
    """Unclassed items on photos that hold an exportable item, counted to ``:limit`` rows."""
    return _UNLABELED_ON_EXPORTABLE.format(exportable=exportable_clause('v'))


def _narrowed(item_filter: ItemFilter | None) -> bool:
    return item_filter is not None and bool(set_fields(item_filter))


async def count_exportable(
    session: AsyncSession,
    project_id: uuid.UUID,
    item_filter: ItemFilter | None = None,
    cap: int = TOTAL_CAP,
) -> Total:
    """What an export would select: exact from the summary with no narrowing, else capped."""
    if not _narrowed(item_filter):
        n = (await session.execute(EXPORTABLE_SUMMARY_SQL, {'project': project_id})).scalar_one()
        return Total.exact(int(n))
    cohort = await export_cohort(session, project_id, item_filter)
    n, capped = await count_export_cohort(session, cohort, cap)
    return Total(n, capped=capped)


async def validated_counts_per_class(
    session: AsyncSession, project_id: uuid.UUID, class_ids: Sequence[int]
) -> tuple[dict[int, int], dict[int, int]]:
    """``({class_id: validated items}, {class_id: held-out validated items})`` for ``class_ids``;
    a class with none counts 0. Items a person excluded are not counted: no export holds them."""
    validated = dict.fromkeys(class_ids, 0)
    test = dict.fromkeys(class_ids, 0)
    if not class_ids:
        return validated, test
    rows = await session.execute(
        PER_CLASS_SQL, {'project': project_id, 'class_ids': list(class_ids)}
    )
    for class_id, holdout, n in rows:
        validated[class_id] += int(n)
        if holdout:
            test[class_id] += int(n)
    return validated, test


async def pending_region_items(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Items that still await region detection or verification (exact: the summary)."""
    params = {'project': project_id, 'statuses': PENDING_STATUSES}
    return int((await session.execute(PENDING_REGION_SQL, params)).scalar_one())


async def unlabeled_on_exportable(
    session: AsyncSession, project_id: uuid.UUID, cap: int = TOTAL_CAP
) -> Total:
    """Unclassed objects on photos an export holds: the objects it leaves as background."""
    sql = text(unlabeled_on_exportable_sql())
    n = (await session.execute(sql, {'project': project_id, 'limit': cap + 1})).scalar_one()
    return Total.of_count(int(n), cap)


__all__ = [
    'count_exportable',
    'pending_region_items',
    'unlabeled_on_exportable',
    'validated_counts_per_class',
]

"""The counts that say whether an export can be made and what it would hold.

The export status, the dataset checklist and the training preflight read the same selection as
the export (:func:`~src.db.repos.export_reads.export_cohort`), so they cannot disagree with it
about what is exportable: the count is the cohort's rows up to the guard's cap, a lower bound
(``capped``) beyond it. The summary ``sum_items_now`` only answers "nothing validated" cheaply.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.config.region_state import RegionStatus
from src.db.queries.item_filter import set_fields
from src.db.queries.item_filter.training_set import exportable_clause
from src.db.repos.export_reads import count_export_cohort, export_cohort
from src.domain.ingest_class_sources import DETECTOR_CLASS_SOURCE
from src.domain.list_totals import TOTAL_CAP, Total


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter

# Validated items a person has not excluded: an upper bound of the cohort (the summary holds no
# review dismissal), so it only settles "nothing to export".
EXPORTABLE_SUMMARY_SQL = text(
    'SELECT coalesce(sum(n), 0)::bigint FROM sum_items_now '
    'WHERE project_id = :project AND class_validated AND NOT excluded'
)
# The cohort's rows of each class, counted to ``:limit`` rows by a lateral probe of
# ``ix_item_state_class_updated`` (project, class, validated). The held-out count probes only a class
# the summary shows holding a held-out item (an upper bound: it cannot see dismissals), so a class
# with none never reads its rows to find that out.
_PER_CLASS = (
    'SELECT k.class_id, t.n, h.n FROM unnest(CAST(:class_ids AS integer[])) AS k(class_id) '
    'CROSS JOIN LATERAL (SELECT count(*) AS n FROM (SELECT 1 FROM item_state s '
    'WHERE s.project_id = :project AND s.class_id = k.class_id AND {exportable} '
    'LIMIT :limit) q) t '
    'CROSS JOIN LATERAL (SELECT count(*) AS n FROM (SELECT 1 FROM item_state s '
    'WHERE s.project_id = :project AND s.class_id = k.class_id AND s.holdout AND {exportable} '
    'AND EXISTS (SELECT 1 FROM sum_items_now m WHERE m.project_id = :project '
    'AND m.class_id = k.class_id AND m.class_validated AND NOT m.excluded AND m.holdout '
    'AND m.n > 0) LIMIT :limit) q) h'
)


def per_class_sql() -> str:
    """The per-class cohort counts: total and held out, each to ``:limit`` rows."""
    return _PER_CLASS.format(exportable=exportable_clause('s'))


COVERAGE_SQL = text(
    'SELECT class_id, '
    'coalesce(sum(n) FILTER (WHERE class_validated), 0)::bigint, '
    'coalesce(sum(n) FILTER (WHERE NOT class_validated), 0)::bigint, '
    'coalesce(sum(n) FILTER (WHERE NOT class_validated AND class_source = :detector), 0)::bigint, '
    'coalesce(sum(n) FILTER (WHERE holdout), 0)::bigint '
    'FROM sum_items_now WHERE project_id = :project AND NOT excluded AND class_id >= 0 '
    'GROUP BY class_id'
)
PENDING_REGION_SQL = text(
    'SELECT coalesce(sum(n), 0)::bigint FROM sum_region_now '
    'WHERE project_id = :project AND region_status = ANY(CAST(:statuses AS text[]))'
)
PENDING_STATUSES = [
    RegionStatus.PENDING_DETECTION.value,
    RegionStatus.PENDING_VERIFICATION.value,
]
# The lateral probe fixes the plan: each unclassed item looks up its photo's items by
# ``ix_item_state_photo_rank`` and the outer ``LIMIT`` stops the walk. A hash semi join would read
# every validated item of the project before the first row.
_UNLABELED_ON_EXPORTABLE = (
    'SELECT count(*) FROM (SELECT 1 FROM item_state u CROSS JOIN LATERAL ('
    'SELECT 1 FROM item_state v WHERE v.photo_key = u.photo_key '
    'AND v.project_id = :project AND {exportable} LIMIT 1) x '
    'WHERE u.project_id = :project AND u.class_id IS NULL AND NOT u.class_validated '
    'AND NOT u.excluded AND NOT u.holdout AND u.review_dismissed_at IS NULL '
    'LIMIT :limit) c'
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
    """What an export would write: the cohort's rows, counted to ``cap`` (``capped`` says at least
    ``cap``). With no narrowing a project the summary shows holds nothing exportable is exactly 0
    without reading ``item_state``: the summary holds every validated item, the cohort fewer."""
    if not _narrowed(item_filter):
        upper = (
            await session.execute(EXPORTABLE_SUMMARY_SQL, {'project': project_id})
        ).scalar_one()
        if not upper:
            return Total.exact(0)
    cohort = await export_cohort(session, project_id, item_filter)
    n, capped = await count_export_cohort(session, cohort, cap)
    return Total(n, capped=capped)


async def validated_counts_per_class(
    session: AsyncSession, project_id: uuid.UUID, class_ids: Sequence[int], cap: int = TOTAL_CAP
) -> tuple[dict[int, int], dict[int, int]]:
    """``({class_id: exportable items}, {class_id: held-out exportable items})`` for ``class_ids``;
    a class with none counts 0. The items are the cohort's (validated, not excluded, not
    dismissed): what an export writes of the class. A count stops at ``cap`` and is then a lower
    bound ("at least"); the floors the callers compare it with are far below the cap, and a class
    shown with its count is always below a floor."""
    validated = dict.fromkeys(class_ids, 0)
    test = dict.fromkeys(class_ids, 0)
    if not class_ids:
        return validated, test
    params = {'project': project_id, 'class_ids': list(class_ids), 'limit': cap + 1}
    for class_id, total, held in await session.execute(text(per_class_sql()), params):
        validated[class_id] = min(int(total), cap)
        test[class_id] = min(int(held), cap)
    return validated, test


class ClassCoverageCounts(NamedTuple):
    """Items of one class (not excluded) by how far a person has checked them."""

    validated: int
    unchecked: int
    detector_only: int
    """Unchecked items only the detector named."""
    test: int


async def coverage_per_class(
    session: AsyncSession, project_id: uuid.UUID
) -> dict[int, ClassCoverageCounts]:
    """``{class_id: counts}`` for every class that holds an item a person has not excluded, from the
    summary (``sum_items_now``, its primary-key range): one read however many items there are."""
    rows = await session.execute(
        COVERAGE_SQL, {'project': project_id, 'detector': DETECTOR_CLASS_SOURCE}
    )
    return {
        int(class_id): ClassCoverageCounts(int(v), int(u), int(d), int(t))
        for class_id, v, u, d, t in rows
    }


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
    'ClassCoverageCounts',
    'count_exportable',
    'coverage_per_class',
    'pending_region_items',
    'per_class_sql',
    'unlabeled_on_exportable',
    'validated_counts_per_class',
]

"""The counts that say whether an export can be made and what it would hold.

The export status, the dataset checklist and the training preflight read the same selection as
the export (:func:`~src.db.repos.export_reads.export_cohort`), so they cannot disagree with it
about what is exportable: the count is the cohort's rows up to the guard's cap, a lower bound
(``capped``) beyond it. The summary ``sum_items_now`` only answers "nothing validated" cheaply: it
holds no detector, so under any training-set choice it is an upper bound.

Every count takes the analyser ids of the detectors switched off (``excluded_detector_ids``,
resolved once by :func:`~src.services.curation.export_choice.resolve_export_choice`); the raw
statements bind them as ``:excluded_detectors``. An empty list keeps every row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.config.region_state import RegionStatus
from src.db.queries.item_filter import set_fields
from src.db.queries.item_filter.training_set import detector_in_clause, exportable_clause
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
_EXCLUDED = 'CAST(:excluded_detectors AS integer[])'

# The cohort's rows of each class, counted to ``:limit`` rows by a lateral probe of
# ``ix_item_state_class_updated`` (project, class, validated); the detector condition is a filter on
# the rows that index finds. The held-out count probes only a class the summary shows holding a
# held-out item (an upper bound: it cannot see dismissals or detectors), so a class with none never
# reads its rows to find that out; the rows it then reads apply the choice.
_PER_CLASS = (
    'SELECT k.class_id, t.n, h.n FROM unnest(CAST(:class_ids AS integer[])) AS k(class_id) '
    'CROSS JOIN LATERAL (SELECT count(*) AS n FROM (SELECT 1 FROM item_state s '
    'WHERE s.project_id = :project AND s.class_id = k.class_id AND {exportable} '
    'AND {in_choice} LIMIT :limit) q) t '
    'CROSS JOIN LATERAL (SELECT count(*) AS n FROM (SELECT 1 FROM item_state s '
    'WHERE s.project_id = :project AND s.class_id = k.class_id AND s.holdout AND {exportable} '
    'AND {in_choice} AND EXISTS (SELECT 1 FROM sum_items_now m WHERE m.project_id = :project '
    'AND m.class_id = k.class_id AND m.class_validated AND NOT m.excluded AND m.holdout '
    'AND m.n > 0) LIMIT :limit) q) h'
)


def per_class_sql() -> str:
    """The per-class cohort counts: total and held out, each to ``:limit`` rows."""
    return _PER_CLASS.format(
        exportable=exportable_clause('s'), in_choice=detector_in_clause('s', _EXCLUDED)
    )


# The photos an export can split for each class: those holding a cohort item of the class, outside
# the frozen test set. An export cuts splits by photo and puts a photo that holds any frozen item in
# test, so a photo with a held-out item of any class does not count. The rows are read through
# ``ix_item_state_class_updated`` like ``_PER_CLASS`` and each distinct photo's held-out lookup is
# ``ix_item_state_photo_rank``; the read stops at ``:limit`` rows. The lookup is a subquery with ``OFFSET 0``
# so the planner cannot turn the ``NOT EXISTS`` into an anti join that reads the project's held-out items once
# per class (O(project), whatever the held-out count the statistics show): the lookup stays by photo.
_PHOTOS_PER_CLASS = (
    'SELECT k.class_id, t.n FROM unnest(CAST(:class_ids AS integer[])) AS k(class_id) '
    'CROSS JOIN LATERAL (SELECT count(DISTINCT q.photo_key) AS n FROM ('
    'SELECT s.photo_key FROM item_state s '
    'WHERE s.project_id = :project AND s.class_id = k.class_id AND {exportable} '
    'AND {in_choice} AND NOT s.holdout AND NOT EXISTS (SELECT 1 FROM (SELECT h.holdout '
    'FROM item_state h WHERE h.photo_key = s.photo_key AND h.project_id = :project OFFSET 0) f '
    'WHERE f.holdout) '
    'LIMIT :limit) q) t'
)


def photos_per_class_sql() -> str:
    """The per-class count of photos an export can split, each read to ``:limit`` rows."""
    return _PHOTOS_PER_CLASS.format(
        exportable=exportable_clause('s'), in_choice=detector_in_clause('s', _EXCLUDED)
    )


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
# The walk starts at the photos that hold an exportable item (the labelled side: a person's work, the
# smaller side of a library) and looks up each photo's items by ``ix_item_state_photo_rank``; the
# outer ``LIMIT`` stops it. Starting from the unclassed items instead reads every one of them when no
# photo mixes the two (half the project at a million items). ``DISTINCT ON`` is a sort-based dedupe
# (no hash), so a photo with two exportable items is counted once. The photo's items come from a
# subquery with ``OFFSET 0``: PostgreSQL does not pull a subquery with ``LIMIT``/``OFFSET`` up into
# the join and does not push the unclassed conditions into it, so the lookup is by photo and the
# planner cannot take the class index (project, class NULL) and filter by photo instead. An unclassed
# object of a switched-off detector is ignored (it is not on the export), and a photo holds an
# exportable item only through a detector that is on.
_UNLABELED_ON_EXPORTABLE = (
    'SELECT count(*) FROM (SELECT 1 FROM ('
    'SELECT DISTINCT ON (v.photo_key) v.photo_key FROM item_state v '
    'WHERE v.project_id = :project AND {exportable} AND {in_choice_v} ORDER BY v.photo_key) ph '
    'CROSS JOIN LATERAL (SELECT 1 FROM ('
    'SELECT s.class_id, s.class_validated, s.excluded, s.holdout, s.review_dismissed_at, '
    's.detector_analyser_id FROM item_state s '
    'WHERE s.photo_key = ph.photo_key AND s.project_id = :project OFFSET 0) u '
    'WHERE u.class_id IS NULL AND NOT u.class_validated AND NOT u.excluded AND NOT u.holdout '
    'AND u.review_dismissed_at IS NULL AND {in_choice_u} LIMIT :limit) x LIMIT :limit) c'
)


def unlabeled_on_exportable_sql() -> str:
    """Unclassed items on photos that hold an exportable item, counted to ``:limit`` rows."""
    return _UNLABELED_ON_EXPORTABLE.format(
        exportable=exportable_clause('v'),
        in_choice_v=detector_in_clause('v', _EXCLUDED),
        in_choice_u=detector_in_clause('u', _EXCLUDED),
    )


def _narrowed(item_filter: ItemFilter | None) -> bool:
    return item_filter is not None and bool(set_fields(item_filter))


async def count_exportable(
    session: AsyncSession,
    project_id: uuid.UUID,
    item_filter: ItemFilter | None = None,
    cap: int = TOTAL_CAP,
    *,
    excluded_detector_ids: Sequence[int],
) -> Total:
    """What an export would write: the cohort's rows, counted to ``cap`` (``capped`` says at least
    ``cap``). With no narrowing a project the summary shows holds nothing exportable is exactly 0
    without reading ``item_state``: the summary holds every validated item, the cohort fewer, so the
    shortcut stays valid under any choice."""
    if not _narrowed(item_filter):
        upper = (
            await session.execute(EXPORTABLE_SUMMARY_SQL, {'project': project_id})
        ).scalar_one()
        if not upper:
            return Total.exact(0)
    cohort = await export_cohort(
        session, project_id, item_filter, excluded_detector_ids=excluded_detector_ids
    )
    n, capped = await count_export_cohort(session, cohort, cap)
    return Total(n, capped=capped)


async def validated_counts_per_class(
    session: AsyncSession,
    project_id: uuid.UUID,
    class_ids: Sequence[int],
    cap: int = TOTAL_CAP,
    *,
    excluded_detector_ids: Sequence[int],
) -> tuple[dict[int, int], dict[int, int]]:
    """``({class_id: exportable items}, {class_id: held-out exportable items})`` for ``class_ids``;
    a class with none counts 0. The items are the cohort's (validated, not excluded, not
    dismissed, box not from a switched-off detector): what an export writes of the class. A count stops at ``cap`` and is then a lower
    bound ("at least"); the floors the callers compare it with are far below the cap, and a class
    shown with its count is always below a floor."""
    validated = dict.fromkeys(class_ids, 0)
    test = dict.fromkeys(class_ids, 0)
    if not class_ids:
        return validated, test
    params = {
        'project': project_id,
        'class_ids': list(class_ids),
        'excluded_detectors': list(excluded_detector_ids),
        'limit': cap + 1,
    }
    for class_id, total, held in await session.execute(text(per_class_sql()), params):
        validated[class_id] = min(int(total), cap)
        test[class_id] = min(int(held), cap)
    return validated, test


async def photos_per_class(
    session: AsyncSession,
    project_id: uuid.UUID,
    class_ids: Sequence[int],
    cap: int = TOTAL_CAP,
    *,
    excluded_detector_ids: Sequence[int],
) -> dict[int, int]:
    """``{class_id: photos}`` for ``class_ids``: the photos an export can split for the class (see
    ``_PHOTOS_PER_CLASS``); a class with none counts 0. The read stops at ``cap`` cohort rows, so a
    count is exact below the cap and a lower bound at it."""
    photos = dict.fromkeys(class_ids, 0)
    if not class_ids:
        return photos
    params = {
        'project': project_id,
        'class_ids': list(class_ids),
        'excluded_detectors': list(excluded_detector_ids),
        'limit': cap + 1,
    }
    for class_id, n in await session.execute(text(photos_per_class_sql()), params):
        photos[class_id] = min(int(n), cap)
    return photos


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
    session: AsyncSession,
    project_id: uuid.UUID,
    cap: int = TOTAL_CAP,
    *,
    excluded_detector_ids: Sequence[int],
) -> Total:
    """Unclassed objects on photos an export holds: the objects it leaves as background. An object
    of a switched-off detector is not one of them (it is ignored, like an excluded one)."""
    sql = text(unlabeled_on_exportable_sql())
    params = {
        'project': project_id,
        'excluded_detectors': list(excluded_detector_ids),
        'limit': cap + 1,
    }
    n = (await session.execute(sql, params)).scalar_one()
    return Total.of_count(int(n), cap)


__all__ = [
    'ClassCoverageCounts',
    'count_exportable',
    'coverage_per_class',
    'pending_region_items',
    'per_class_sql',
    'photos_per_class',
    'photos_per_class_sql',
    'unlabeled_on_exportable',
    'validated_counts_per_class',
]

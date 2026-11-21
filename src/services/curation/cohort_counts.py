"""How many items each training cohort holds, read from the record.

A cohort is the items a filter selects (a crop cohort: ``GET /crops``'s item filter) or a
``training_candidates`` mode (the items with a matching box). The totals are capped counts in a
budget (P4); the summary adds one grouped statement per cohort, never one per class (P13).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.queries.item_filter import (
    FilterNotMovedError,
    FilterSql,
    item_filter_sql,
    visibility_clauses,
)
from src.db.queries.totals import count_items
from src.db.repos.cohort_counts import CountGroup, grouped_item_counts
from src.db.repos.item_reads import resolve_scope
from src.db.session import project_tx
from src.domain.list_totals import TOTAL_CAP, Total
from src.services.curation.cohort_summary import CohortCount
from src.services.curation.training_candidates import candidate_mode, candidate_where


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.detection_profile import DetectionProfile
    from src.domain.item_filter import ItemFilter

MAX_GROUPS = 5000
"""Classes (or detector names) one cohort's grouped count reads."""

GROUPED_BUDGET_MS = 2_000
"""A grouped count that runs over this answers no counts for its cohort: its total and every group
are served unknown (``Total.not_counted``, ``CohortCount.groups_unknown``)."""


@dataclass(frozen=True)
class CohortQuery:
    """One cohort: the item filter its rows are listed with, and for a region cohort its mode."""

    item_filter: ItemFilter
    mode: str | None = None


async def _where(
    session: AsyncSession, project_id: uuid.UUID, q: CohortQuery, profile: DetectionProfile
) -> FilterSql:
    scope = await resolve_scope(session, project_id, q.item_filter)
    if q.mode is not None:
        return candidate_where(
            candidate_mode(q.mode, profile), scope, q.item_filter, with_boxes=True
        )
    # a crop cohort counts what ``GET /crops`` lists: the holdout and set-aside items are hidden
    return item_filter_sql(
        q.item_filter, scope, extra=visibility_clauses(include_test=False, include_excluded=False)
    )


async def _where_or_unmoved(
    session: AsyncSession, project_id: uuid.UUID, q: CohortQuery, profile: DetectionProfile
) -> FilterSql | None:
    """The cohort's filter, or ``None`` when it reads a family not on the record yet (raised before
    any statement): that cohort is served unknown, never zero, so the others still answer."""
    try:
        return await _where(session, project_id, q, profile)
    except FilterNotMovedError:
        return None


async def cohort_totals(
    session: AsyncSession,
    project_id: uuid.UUID,
    queries: Sequence[CohortQuery],
    profile: DetectionProfile,
) -> list[Total]:
    """The size of each cohort, in one transaction; a cohort of a family not on the record yet is
    served unknown.

    Raises:
        UnknownCandidateModeError: a region cohort names no mode.
        ValueError: as :func:`item_filter_sql`.
    """
    totals: list[Total] = []
    async with project_tx(session, project_id):
        for q in queries:
            where = await _where_or_unmoved(session, project_id, q, profile)
            if where is None:
                totals.append(Total.not_counted())
                continue
            totals.append(await count_items(session, project_id, where, cap=TOTAL_CAP))
    return totals


async def _count(
    session: AsyncSession,
    project_id: uuid.UUID,
    q: CohortQuery,
    group: CountGroup,
    profile: DetectionProfile,
) -> CohortCount:
    where = await _where_or_unmoved(session, project_id, q, profile)
    if where is None:
        return CohortCount(Total.not_counted(), {}, groups_unknown=True)
    total = await count_items(session, project_id, where, cap=TOTAL_CAP)
    groups = await grouped_item_counts(
        session, project_id, where, group, limit=MAX_GROUPS, budget_ms=GROUPED_BUDGET_MS
    )
    if groups is None:
        return CohortCount(Total.not_counted(), {}, groups_unknown=True)
    return CohortCount(total, groups)


async def cohort_summary_counts(
    session: AsyncSession,
    project_id: uuid.UUID,
    queries: Sequence[CohortQuery],
    undecided: CohortQuery,
    profile: DetectionProfile,
) -> tuple[list[CohortCount], CohortCount]:
    """Each cohort's total and its items per class, then the undecided cohort's total and its
    items per detector name; one transaction, so the matrix is one snapshot."""
    async with project_tx(session, project_id):
        counts = [await _count(session, project_id, q, 'class_id', profile) for q in queries]
        return counts, await _count(session, project_id, undecided, 'detector_class_name', profile)

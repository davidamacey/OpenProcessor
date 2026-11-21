"""The totals a project list and the queue gauges show, read from the summaries (15b P3).

One grouped statement per summary however many projects are asked for, never one per project:
``sum_items_now`` (items, validated, held out), ``sum_photos_now`` (images) and ``sum_region_now``
(the two queues). The views add the deltas not yet compacted, so a total is exact. They are
``security_invoker``, so the caller's transaction scope applies: a ``project_tx`` read answers
only its own project, a ``deployment_tx`` read every project asked for.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.config.region_state import RegionStatus


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class ProjectTotals(NamedTuple):
    images: int
    items: int
    validated: int
    holdout: int
    pending_detection: int
    pending_verification: int


ITEMS_SQL = text(
    'SELECT project_id, coalesce(sum(n), 0)::bigint, '
    'coalesce(sum(n) FILTER (WHERE class_validated), 0)::bigint, '
    'coalesce(sum(n) FILTER (WHERE holdout), 0)::bigint '
    'FROM sum_items_now WHERE project_id = ANY(CAST(:ids AS uuid[])) GROUP BY project_id'
)
PHOTOS_SQL = text(
    'SELECT project_id, coalesce(sum(n), 0)::bigint FROM sum_photos_now '
    'WHERE project_id = ANY(CAST(:ids AS uuid[])) GROUP BY project_id'
)
REGION_SQL = text(
    'SELECT project_id, region_status, coalesce(sum(n), 0)::bigint FROM sum_region_now '
    'WHERE project_id = ANY(CAST(:ids AS uuid[])) '
    'AND region_status = ANY(CAST(:statuses AS text[])) GROUP BY project_id, region_status'
)
QUEUE_STATUSES = [RegionStatus.PENDING_DETECTION.value, RegionStatus.PENDING_VERIFICATION.value]


async def project_totals(
    session: AsyncSession, project_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, ProjectTotals]:
    """The totals of each project in ``project_ids``; a project with no summary row is all zeros."""
    if not project_ids:
        return {}
    ids = list(dict.fromkeys(project_ids))
    items = {r[0]: r for r in await session.execute(ITEMS_SQL, {'ids': ids})}
    photos = {r[0]: r[1] for r in await session.execute(PHOTOS_SQL, {'ids': ids})}
    queued: dict[tuple[uuid.UUID, str], int] = {
        (r[0], r[1]): r[2]
        for r in await session.execute(REGION_SQL, {'ids': ids, 'statuses': QUEUE_STATUSES})
    }
    totals: dict[uuid.UUID, ProjectTotals] = {}
    for project in ids:
        _, n_items, n_validated, n_holdout = items.get(project, (project, 0, 0, 0))
        totals[project] = ProjectTotals(
            images=photos.get(project, 0),
            items=n_items,
            validated=n_validated,
            holdout=n_holdout,
            pending_detection=queued.get((project, RegionStatus.PENDING_DETECTION.value), 0),
            pending_verification=queued.get((project, RegionStatus.PENDING_VERIFICATION.value), 0),
        )
    return totals

"""The dashboard's counts from the record (15b P3 and P13): the rows ``GET /stats/dataset`` rolls up.

With no item filter every statement is one grouped read of a ``_now`` view over the project's
key range (``sum_items_now``, ``sum_region_now``, ``sum_box_now``): exact, base rows plus the
deltas not yet compacted. With a filter the same shapes are grouped over the items the filter
selects (P13, one statement per shape). Both produce rows keyed like the summaries: a missing
class is ``NO_CLASS`` and a missing text is ``''``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from src.domain.tallies import NO_CLASS


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql


class ItemRow(NamedTuple):
    source: str
    class_id: int
    class_source: str
    class_validated: bool
    holdout: bool
    n: int


class RegionRow(NamedTuple):
    region_status: str
    region_validated: bool
    region_verifier: str
    n: int


class BoxRow(NamedTuple):
    detector: str
    state: str
    n: int


ITEMS_SQL = text(
    'SELECT source, class_id, class_source, class_validated, holdout, sum(n)::bigint AS n '
    'FROM sum_items_now WHERE project_id = :project '
    'GROUP BY source, class_id, class_source, class_validated, holdout'
)
REGION_SQL = text(
    'SELECT region_status, region_validated, region_verifier, sum(n)::bigint AS n '
    'FROM sum_region_now WHERE project_id = :project '
    'GROUP BY region_status, region_validated, region_verifier'
)
BOX_SQL = text(
    'SELECT detector, state, sum(n)::bigint AS n FROM sum_box_now WHERE project_id = :project '
    'GROUP BY detector, state'
)

_FILTERED_ITEMS = (
    'SELECT p.source AS source, coalesce(s.class_id, {no_class}) AS class_id, '
    "coalesce(s.class_source, '') AS class_source, s.class_validated, s.holdout, "
    'count(*)::bigint AS n '
    'FROM item_state s JOIN photos p ON p.photo_key = s.photo_key '
    'AND p.project_id = :flt_project '
    'WHERE s.project_id = :flt_project{where} '
    'GROUP BY 1, 2, 3, 4, 5'
)
_FILTERED_REGION = (
    "SELECT coalesce(s.region_status, '') AS region_status, s.region_validated, "
    "coalesce(s.region_verifier, '') AS region_verifier, count(*)::bigint AS n "
    'FROM item_state s WHERE s.project_id = :flt_project{where} GROUP BY 1, 2, 3'
)
_FILTERED_BOX = (
    "SELECT coalesce(b.detector, '') AS detector, b.state, count(*)::bigint AS n "
    'FROM item_state s JOIN box_state b ON b.item_key = s.item_key '
    'AND b.project_id = :flt_project '
    'WHERE s.project_id = :flt_project{where} GROUP BY 1, 2'
)


async def unfiltered_rows(
    session: AsyncSession, project_id: uuid.UUID
) -> tuple[list[ItemRow], list[RegionRow], list[BoxRow]]:
    """The whole project's rows, exact from the summaries."""
    params = {'project': project_id}
    items = [ItemRow(*r) for r in await session.execute(ITEMS_SQL, params)]
    regions = [RegionRow(*r) for r in await session.execute(REGION_SQL, params)]
    boxes = [BoxRow(*r) for r in await session.execute(BOX_SQL, params)]
    return items, regions, boxes


async def filtered_rows(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql
) -> tuple[list[ItemRow], list[RegionRow], list[BoxRow]]:
    """The rows of the items ``where`` selects (P13), the same shapes as :func:`unfiltered_rows`."""
    params = {**where.params, 'flt_project': project_id}
    clause = f' AND {where.where}' if where.where else ''
    items = [
        ItemRow(*r)
        for r in await session.execute(
            text(_FILTERED_ITEMS.format(no_class=NO_CLASS, where=clause)), params
        )
    ]
    regions = [
        RegionRow(*r)
        for r in await session.execute(text(_FILTERED_REGION.format(where=clause)), params)
    ]
    boxes = [
        BoxRow(*r) for r in await session.execute(text(_FILTERED_BOX.format(where=clause)), params)
    ]
    return items, regions, boxes

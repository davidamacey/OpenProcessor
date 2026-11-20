"""``GET /review/{queue}`` and its locate, read from the record (15b P1, P3, P4, P5, P8).

A queue is the item filter with ``review_tab`` set (the SQL of :mod:`src.db.queries.item_filter.review`)
plus the review-only conjuncts of :func:`review_filter`, paged by the same keyset statements as
``GET /crops`` (:mod:`src.services.curation.crop_listing`). A queue of a family that has not moved
raises ``FilterNotMovedError`` or ``SortNotMovedError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.queries.item_filter import (
    FilterNotMovedError,
    item_filter_sql,
    refuse_pending,
    visibility_clauses,
)
from src.db.queries.item_filter.review import region_status_sql
from src.db.repos.item_reads import object_sort, read_item_page, resolve_scope
from src.db.repos.item_records import ItemRecord, load_item_records
from src.db.session import project_tx
from src.services.curation.crop_listing import CropLocation, bind_sort
from src.services.curation.list_counts import (
    CarriedCounts,
    carried_counts,
    first_page_totals,
    list_total,
)
from src.services.curation.list_cursor import decode_cursor_state, split_rows
from src.services.curation.list_locate import locate_in_record
from src.services.curation.review_filters import REGION_STATUS_DEFAULT
from src.services.curation.review_tabs import TAB_FILTER_DEFAULTS, tab_filters


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter
    from src.domain.list_totals import Total
    from src.services.curation.review_filters import ReviewFilters


def _score_floor(floor: float) -> str:
    """Items scored below ``floor`` are left out; an unscored item stays. ``floor`` is formatted
    from a checked float, never from text."""
    if not math.isfinite(floor):
        msg = 'min_mistakenness must be a finite number'
        raise ValueError(msg)
    return (
        'NOT EXISTS (SELECT 1 FROM item_scores sc WHERE sc.item_key = s.item_key '
        f"AND sc.kind = 'mistakenness' AND sc.score < {float(floor)!r})"  # nosec B608  a checked finite float, no input text
    )


def review_filter(tab: str, filters: ReviewFilters) -> tuple[ItemFilter, list[str]]:
    """``(item filter, extra conjuncts)`` of the queue ``tab`` under ``filters``.

    Raises:
        FilterNotMovedError: ``hide_near_duplicates`` (the near-duplicate family has not moved).
        ValueError: a bad ``region_status`` or score floor.
    """
    allowed = tab_filters(tab)
    update: dict[str, object] = {}
    rank_limit = (
        filters.max_rank
        if filters.max_rank is not None
        else TAB_FILTER_DEFAULTS.get(tab, {}).get('max_rank')
    )
    if rank_limit is not None and 'max_rank' in allowed:
        update['max_rank'] = rank_limit
    if filters.min_blur_ratio is not None:
        update['min_blur_ratio'] = filters.min_blur_ratio
    if filters.source:
        update['source'] = filters.source
    if filters.on_negative_frame is not None:
        update['on_negative_frame'] = filters.on_negative_frame
    if filters.text and tab == 'regions' and 'text' in allowed:
        update['region_text'] = filters.text
        update['region_text_match'] = filters.region_text_match or 'fragment'
    extra: list[str] = []
    status = filters.region_status or REGION_STATUS_DEFAULT
    if tab == 'regions' and status != REGION_STATUS_DEFAULT:
        extra.append(region_status_sql(status))
    else:
        update['review_tab'] = tab
    if filters.hide_near_duplicates:
        raise FilterNotMovedError('near duplicates', ('hide_near_duplicates',))
    if filters.combine_conflict:
        extra.append('s.combine_conflict')
    if filters.min_mistakenness is not None:
        extra.append(_score_floor(filters.min_mistakenness))
    return filters.item.model_copy(update=update), extra


@dataclass(frozen=True)
class ReviewPage:
    """One page of a queue: the records in page order, the next cursor and the first page's counts."""

    records: list[ItemRecord]
    next_cursor: str | None
    counts: CarriedCounts


async def review_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    tab: str,
    filters: ReviewFilters,
    *,
    order: str,
    cursor: str | None,
    limit: int,
) -> ReviewPage:
    """A page of the queue in ``order`` (a record sort id), read in one transaction.

    Raises :class:`~src.services.curation.list_cursor.CursorError`, ``FilterNotMovedError``,
    ``SortNotMovedError`` or ``ValueError`` as :func:`crop_page` does."""
    f, extra_filter = review_filter(tab, filters)
    refuse_pending(f)
    sort = object_sort(order)
    state = None if cursor is None else decode_cursor_state(cursor, sort.spec)
    carried = carried_counts(cursor, sort_id=order)
    extra = [
        *visibility_clauses(include_test=filters.include_test, include_excluded=False),
        *extra_filter,
    ]
    async with project_tx(session, project_id):
        scope = await resolve_scope(session, project_id, f)
        sort = await bind_sort(session, project_id, sort)
        where = item_filter_sql(f, scope, extra=extra)
        counts = carried or await first_page_totals(
            session,
            project_id,
            f,
            scope,
            where,
            include_test=filters.include_test,
            include_excluded=False,
        )
        page = await read_item_page(
            session,
            project_id,
            f,
            scope,
            sort,
            state=state,
            limit=limit,
            total=counts.total,
            extra=extra,
        )
        kept, next_cursor = split_rows(
            page.rows, sort.spec, limit, counts.as_carry(), path=page.path
        )
        records = await load_item_records(session, [int(r['item_key']) for r in kept])
    return ReviewPage(records, next_cursor, counts)


async def review_locate(
    session: AsyncSession,
    project_id: uuid.UUID,
    tab: str,
    filters: ReviewFilters,
    *,
    order: str,
    crop_id: uuid.UUID,
) -> CropLocation:
    """P5: the position of ``crop_id`` in the queue :func:`review_page` serves for the same arguments."""
    f, extra_filter = review_filter(tab, filters)
    refuse_pending(f)
    sort = object_sort(order)
    extra = [
        *visibility_clauses(include_test=filters.include_test, include_excluded=False),
        *extra_filter,
    ]
    async with project_tx(session, project_id):
        scope = await resolve_scope(session, project_id, f)
        sort = await bind_sort(session, project_id, sort)
        where = item_filter_sql(f, scope, extra=extra)
        total = await list_total(
            session,
            project_id,
            f,
            scope,
            where,
            include_test=filters.include_test,
            include_excluded=False,
        )
        found = await locate_in_record(
            session, project_id, f, scope, sort, crop_id, total, extra=extra
        )
    return CropLocation(found, total)


@dataclass(frozen=True)
class TabTotal:
    """What the rail says of one queue: its total, or why it cannot be read yet (the family of its
    filter has not moved)."""

    total: Total | None
    unavailable: str | None


async def review_tab_totals(
    session: AsyncSession, project_id: uuid.UUID, tabs: list[str], filters: ReviewFilters
) -> dict[str, TabTotal]:
    """The total of each queue in ``tabs`` under ``filters``, in one transaction: a summary sum
    where the filter is summary keys, else a capped count. A queue of a family that has not moved
    is served unavailable with the sentence of its error, never as zero.

    Raises:
        ValueError: a bad filter value (``region_status``, score floor).
    """
    out: dict[str, TabTotal] = {}
    async with project_tx(session, project_id):
        for tab in tabs:
            try:
                f, extra_filter = review_filter(tab, filters)
                refuse_pending(f)
                extra = [
                    *visibility_clauses(include_test=filters.include_test, include_excluded=False),
                    *extra_filter,
                ]
                scope = await resolve_scope(session, project_id, f)
                where = item_filter_sql(f, scope, extra=extra)
            except FilterNotMovedError as exc:
                out[tab] = TabTotal(None, str(exc))
                continue
            total = await list_total(
                session,
                project_id,
                f,
                scope,
                where,
                include_test=filters.include_test,
                include_excluded=False,
            )
            out[tab] = TabTotal(total, None)
    return out

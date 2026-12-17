"""One page of ``GET /regions`` rows read from the record (15b section 9).

A request that selects boxes (a box filter, or none and no ``status``) pages its items newest
first by ``item_key`` over the box index its filters name (X6, X26, X27), and each page item's
matching boxes are its rows. A request with only an item-level ``status`` pages items and answers
one item row each. Runs inside one ``project_tx`` so the statements see one snapshot.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from src.config.region_state import RegionStatus
from src.db.queries.item_filter import FilterScope, FilterSql, item_filter_sql, visibility_clauses
from src.db.queries.item_filter.boxes import (
    BoxPageFilter,
    box_count_where,
    box_items_statement,
    box_rows_count_statement,
    box_rows_statement,
    items_only_statement,
)
from src.db.queries.item_filter.scope import Binder
from src.db.queries.totals import count_items
from src.db.repos.item_reads import ids_to_item_keys, resolve_scope
from src.db.repos.item_records import ItemRecord, load_item_records
from src.db.repos.region_page_reads import rows as run_rows, scalar as run_scalar
from src.db.session import project_tx
from src.domain.list_totals import TOTAL_CAP, Total
from src.domain.wire_ids import parse_wire
from src.services.curation import project_features
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.curation.region_rows import as_row
from src.services.curation.region_text_search import resolve_box_text, scope_with_box_text
from src.services.curation.wire import serialize_records


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.detection_profile import DetectionProfile
    from src.domain.item_filter import ItemFilter
    from src.domain.region_text import TextMatch

REGION_SORT = 'item_key:desc'
DEFAULT_BOX_STATES = ('accepted', RegionStatus.FALSE_POSITIVE.value)
"""The boxes a region browse is about when it names neither a box state nor an item status."""


@dataclass(frozen=True)
class RegionRowPage:
    """A page: the records of its items in order, its rows as ``(item_key, box_id)`` (``None``: an
    item-level row), the cursor of the next page, and the two totals."""

    records: dict[int, ItemRecord]
    rows: list[tuple[int, str | None]]
    next_cursor: str | None
    total: Total
    total_rows: Total


def _item_where(
    f: ItemFilter,
    scope: FilterScope,
    *,
    status: str | None,
    verified: bool | None,
    include_test: bool,
) -> FilterSql:
    """The item filter plus the two item-level region fields, over ``item_state s``."""
    extra = visibility_clauses(include_test=include_test, include_excluded=True)
    base = item_filter_sql(f, scope, extra=extra)
    parts = [base.where] if base.where else []
    params: dict[str, object] = dict(base.params)
    if status is not None:
        parts.append('s.region_status = :rg_status')
        params['rg_status'] = status
    if verified is not None:
        parts.append(
            'EXISTS (SELECT 1 FROM item_region_results r WHERE r.item_key = s.item_key '
            'AND r.project_id = s.project_id AND r.verified = :rg_verified)'
        )
        params['rg_verified'] = verified
    return FilterSql(' AND '.join(parts), params)


def _after(cursor: str | None) -> int | None:
    if cursor is None:
        return None
    after = decode_cursor(cursor, sort_id=REGION_SORT)
    if len(after) != 1 or not isinstance(after[0], int):
        msg = 'cursor is not one this route served'
        raise CursorError(msg)
    return after[0]


@dataclass(frozen=True)
class BoxQuery:
    """The box filters of ``GET /regions``; every one holds on the SAME box. ``text`` with no
    ``text_match`` reads as a fragment."""

    box_state: str | None = None
    detector: str | None = None
    min_score: float | None = None
    max_score: float | None = None
    text: str | None = None
    text_match: TextMatch | None = None
    cluster_uid: str | None = None
    """A cluster of the serving region-box partition (a uuid; any other text is a ``ValueError``)."""
    min_sharpness: float | None = None
    max_exposure: float | None = None


async def region_row_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    box: BoxQuery,
    profile: DetectionProfile,
    *,
    status: str | None,
    verified: bool | None,
    include_test: bool,
    cursor: str | None,
    limit: int,
) -> RegionRowPage:
    """The page ``GET /regions`` serves, read in one transaction.

    Raises:
        CursorError: a cursor another route minted.
        FilterNotMovedError, TextTooShortError, FuzzyNotSupportedError, ValueError: as
            :func:`item_filter_sql` and :func:`resolve_box_text`.
    """
    async with project_tx(session, project_id):
        scope, filter_text = await scope_with_box_text(
            session, project_id, f, await resolve_scope(session, project_id, f), profile
        )
        totals_unknown = filter_text is not None and filter_text.total_unknown
        boxes = BoxPageFilter(
            states=(box.box_state,) if box.box_state else (),
            detector=box.detector,
            min_score=box.min_score,
            max_score=box.max_score,
            cluster_uid=None if box.cluster_uid is None else uuid.UUID(box.cluster_uid),
            min_sharpness=box.min_sharpness,
            max_exposure=box.max_exposure,
        )
        if box.text:
            resolved = await resolve_box_text(
                session, project_id, box.text, box.text_match or 'fragment', profile
            )
            boxes = replace(boxes, text=resolved.query, text_keys=resolved.item_keys)
            totals_unknown = totals_unknown or resolved.total_unknown
        item_level = status is not None and not boxes.has_box_filter()
        if not boxes.states and status is None:
            boxes = replace(boxes, states=DEFAULT_BOX_STATES)
        where = _item_where(f, scope, status=status, verified=verified, include_test=include_test)
        return await read_box_page(
            session,
            project_id,
            boxes,
            where,
            item_level=item_level,
            cursor=cursor,
            limit=limit,
            totals_unknown=totals_unknown,
        )


async def read_box_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    boxes: BoxPageFilter,
    where: FilterSql,
    *,
    item_level: bool,
    cursor: str | None,
    limit: int,
    totals_unknown: bool = False,
) -> RegionRowPage:
    """One page of items (and their matching boxes) for ``boxes`` over the items ``where`` selects
    (over ``item_state s``). Runs inside the caller's ``project_tx``: every statement reads one
    snapshot. ``totals_unknown``: the caller's text candidates reached their cap, so a count over
    them would undercount; neither total is counted and both are served unknown.

    Raises:
        CursorError: a cursor another route minted.
    """
    after = _after(cursor)
    mine = Binder(prefix='bx')
    params: dict[str, Any] = {'flt_project': project_id}
    if item_level:
        sql = items_only_statement(where.where, mine, after=after, limit=limit + 1)
    else:
        sql = box_items_statement(boxes, where.where, mine, after=after, limit=limit + 1)
    found = [
        int(r[0]) for r in await run_rows(session, sql, {**where.params, **mine.params, **params})
    ]
    keys, more = found[:limit], len(found) > limit
    rows = await _page_rows(session, boxes, keys, params, item_level=item_level)
    records = await load_item_records(session, keys)
    if totals_unknown:
        total = total_rows = Total.not_counted()
    else:
        total, total_rows = await _totals(session, project_id, boxes, where, item_level=item_level)
    next_cursor = encode_cursor(REGION_SORT, [keys[-1]]) if more and keys else None
    return RegionRowPage({r.item_key: r for r in records}, rows, next_cursor, total, total_rows)


def totals_wire(total: Total, total_rows: Total) -> dict[str, Any]:
    """The six total fields of a region page: the item count and the row count, each with whether
    it is capped or unfinished (``total_unknown``: ``n`` means nothing)."""
    return {
        **total.as_wire(),
        'total_rows': total_rows.n,
        'total_rows_capped': total_rows.capped,
        'total_rows_unknown': total_rows.unknown,
    }


def region_page_to_wire(
    page: RegionRowPage,
    limit: int,
    row_keys: Mapping[str, Any] | None = None,
    *,
    probe_floor: float,
) -> dict[str, Any]:
    """The ``RegionRowPage`` envelope: each row is its item's wire item plus ``region_box_id`` and
    the route's own ``row_keys``, then :func:`totals_wire`."""
    wire = dict(
        zip(
            page.records,
            serialize_records(list(page.records.values()), probe_floor=probe_floor),
            strict=True,
        )
    )
    return {
        'items': [as_row(wire[key], box_id, **(row_keys or {})) for key, box_id in page.rows],
        **totals_wire(page.total, page.total_rows),
        'next_cursor': page.next_cursor,
        'limit': limit,
    }


async def rows_for_pairs(
    session: AsyncSession,
    project_id: uuid.UUID,
    pairs: Sequence[tuple[str, str | None, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Rows for ``(crop_id, region_box_id, row_keys)`` triples, in order, for routes that pick
    their boxes themselves (the FP matcher's scored list, a cluster card's representatives). One
    read for all of them; an item that no longer exists, or an id that is not a crop id, yields no
    row."""
    parsed: list[tuple[str, str | None, dict[str, Any]]] = []
    for crop_id, box_id, row_keys in pairs:
        if parse_wire(crop_id) is not None:
            parsed.append((crop_id, box_id, row_keys))
    if not parsed:
        return []
    async with project_tx(session, project_id):
        keys = await ids_to_item_keys(
            session, project_id, [uuid.UUID(c) for c in dict.fromkeys(c for c, _b, _k in parsed)]
        )
        records = await load_item_records(session, keys)
        probe_floor = (
            await project_features.read(session, project_id)
        ).probe_actionable_min_confidence
    wire = {w['crop_id']: w for w in serialize_records(records, probe_floor=probe_floor)}
    return [as_row(wire[c], box_id, **row_keys) for c, box_id, row_keys in parsed if c in wire]


async def _page_rows(
    session: AsyncSession,
    boxes: BoxPageFilter,
    keys: list[int],
    params: dict[str, Any],
    *,
    item_level: bool,
) -> list[tuple[int, str | None]]:
    if item_level:
        return [(k, None) for k in keys]
    if not keys:
        return []
    binder = Binder(prefix='bx')
    sql = box_rows_statement(boxes, binder, keys=keys)
    return [
        (int(r[0]), str(r[1])) for r in await run_rows(session, sql, {**binder.params, **params})
    ]


async def _totals(
    session: AsyncSession,
    project_id: uuid.UUID,
    boxes: BoxPageFilter,
    where: FilterSql,
    *,
    item_level: bool,
) -> tuple[Total, Total]:
    if item_level:
        total = await count_items(session, project_id, where, cap=TOTAL_CAP)
        return total, total
    binder = Binder(prefix='bx')
    has_box = box_count_where(boxes, binder)
    items = FilterSql(
        ' AND '.join(p for p in (has_box, where.where) if p), {**where.params, **binder.params}
    )
    total = await count_items(session, project_id, items, cap=TOTAL_CAP)
    rows_binder = Binder(prefix='bx')
    sql = box_rows_count_statement(boxes, where.where, rows_binder, cap=TOTAL_CAP)
    n = await run_scalar(
        session, sql, {**where.params, **rows_binder.params, 'flt_project': project_id}
    )
    return total, Total.of_count(int(n), TOTAL_CAP)

"""Query building for ``GET /crops``: the filter clauses, the search body and
the ordered-id fetch. Kept out of the router so it stays a thin HTTP layer."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter import (
    item_filter_sql,
    refuse_pending,
    visibility_clauses as visibility_sql,
)
from src.db.repos.item_reads import (
    ObjectSort,
    class_ids_by_name,
    hidden_counts_rows,
    ids_to_item_keys,
    object_sort,
    read_item_page,
)
from src.db.repos.item_records import ItemRecord, load_item_records
from src.db.repos.selection_reads import parse_crop_ids
from src.db.session import project_tx
from src.domain.item_filter import ItemFilter
from src.services.curation.list_counts import (
    CarriedCounts,
    carried_counts,
    first_page_totals,
    list_total,
)
from src.services.curation.list_cursor import decode_cursor_state, split_rows
from src.services.curation.list_locate import Absent, ListLocation, locate_in_record
from src.services.curation.region_text_search import resolve_item_scope


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.list_totals import Total

MAX_IDS = 500


def merge_crop_filter(
    item_filter_params: dict[str, Any], route_params: dict[str, Any]
) -> ItemFilter:
    """The shared filter with the route's own params; one builder reads them all.

    Raises ``ValueError`` for a malformed filter value."""
    return ItemFilter(
        **item_filter_params,
        **{k: v for k, v in route_params.items() if v is not None},
    )


async def bind_sort(session: AsyncSession, project_id: uuid.UUID, sort: ObjectSort) -> ObjectSort:
    """``sort`` with the values it reads from the registry: the class ids in name order for the
    ``class_name`` sort."""
    if not sort.spec.sort_id.startswith('class_name:'):
        return sort
    ids = await class_ids_by_name(session, project_id)
    return replace(sort, params={**(sort.params or {}), 'flt_ids_by_name': ids})


@dataclass(frozen=True)
class CropPage:
    """One page of the object list: the records in page order, the next cursor, and what the first
    page counted (carried by every later cursor)."""

    records: list[ItemRecord]
    next_cursor: str | None
    counts: CarriedCounts


async def crop_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    *,
    sort_id: str,
    include_test: bool,
    include_excluded: bool,
    cursor: str | None,
    limit: int,
) -> CropPage:
    """A page of the items ``f`` matches in ``sort_id`` order, read from the record in one
    transaction (statements of 15b P1, P2, P3, P4).

    Raises :class:`~src.services.curation.list_cursor.CursorError` for a foreign cursor,
    :class:`~src.db.queries.item_filter.FilterNotMovedError` for a family that has not moved, and
    ``ValueError`` for a malformed filter or sort."""
    refuse_pending(f)
    sort = object_sort(sort_id)
    state = None if cursor is None else decode_cursor_state(cursor, sort.spec)
    carried = carried_counts(cursor, sort_id=sort_id)
    extra = visibility_sql(include_test=include_test, include_excluded=include_excluded)
    async with project_tx(session, project_id):
        scope = await resolve_item_scope(session, project_id, f)
        sort = await bind_sort(session, project_id, sort)
        where = item_filter_sql(f, scope, extra=extra)
        counts = carried or await first_page_totals(
            session,
            project_id,
            f,
            scope,
            where,
            include_test=include_test,
            include_excluded=include_excluded,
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
    return CropPage(records, next_cursor, counts)


async def hidden_wire(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    *,
    include_test: bool,
    include_excluded: bool,
) -> dict[str, Any]:
    """What the list hides for ``f`` (the wire ``hidden`` block), read from the record, for the
    computed orders that rank a pool outside the page statement.

    Raises :class:`~src.db.queries.item_filter.FilterNotMovedError` for a family that has not
    moved."""
    refuse_pending(f)
    async with project_tx(session, project_id):
        scope = await resolve_item_scope(session, project_id, f)
        hidden = await hidden_counts_rows(
            session,
            project_id,
            f,
            scope,
            include_test=include_test,
            include_excluded=include_excluded,
        )
    return {
        'test_holdout': hidden.test_holdout,
        'excluded': hidden.excluded,
        'capped': hidden.capped,
    }


@dataclass(frozen=True)
class CropLocation:
    """Where a crop sits in its list, with the list's totals; or why it is not in it."""

    where: ListLocation | Absent
    total: Total


async def crop_locate(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    *,
    sort_id: str,
    include_test: bool,
    include_excluded: bool,
    crop_id: uuid.UUID,
) -> CropLocation:
    """P5: the position of ``crop_id`` in the list ``crop_page`` serves for the same arguments."""
    refuse_pending(f)
    sort = object_sort(sort_id)
    extra = visibility_sql(include_test=include_test, include_excluded=include_excluded)
    async with project_tx(session, project_id):
        scope = await resolve_item_scope(session, project_id, f)
        sort = await bind_sort(session, project_id, sort)
        where = item_filter_sql(f, scope, extra=extra)
        total = await list_total(
            session,
            project_id,
            f,
            scope,
            where,
            include_test=include_test,
            include_excluded=include_excluded,
        )
        found = await locate_in_record(
            session, project_id, f, scope, sort, crop_id, total, extra=extra
        )
    return CropLocation(found, total)


async def crop_records_by_wire_ids(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str]
) -> list[ItemRecord]:
    """`crop_records_by_ids` for wire strings: a string that is not a UUID names no crop."""
    return await crop_records_by_ids(session, project_id, parse_crop_ids(crop_ids))


async def crop_records_by_ids(
    session: AsyncSession,
    project_id: uuid.UUID,
    crop_ids: Sequence[uuid.UUID],
    *,
    with_masks: bool = False,
) -> list[ItemRecord]:
    """The records of the crops that exist, in the order asked, missing ids dropped."""
    async with project_tx(session, project_id):
        keys = await ids_to_item_keys(session, project_id, crop_ids)
        return await load_item_records(session, keys, with_masks=with_masks)

"""Where an item sits in a sorted list, and the cursors that resume the list around it.

``before_query`` turns a sort and one document into the query for the items that sort strictly
before it, so the position is one ``count`` whatever the depth. The cursor of the page that starts
at the item is the sort values of the item before it, found by reading the same query once in the
reversed order. Every cursored list that offers a locate (`/crops`, `/review/{tab}`, `/images`)
goes through :func:`locate_item`.

* search_after: https://docs.opensearch.org/latest/search-plugins/searching-data/paginate/
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.db.repos.item_reads import locate_rows
from src.domain.wire_ids import to_wire
from src.services.curation import review_sorts
from src.services.curation.list_cursor import cursor_for_row, encode_cursor


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterScope
    from src.db.repos.item_reads import ObjectSort
    from src.domain.item_filter import ItemFilter
    from src.domain.list_totals import Total


class UnlocatableSortError(ValueError):
    """A sort clause this module can't express as a range query."""


def _sort_key(entry: dict[str, Any] | str) -> tuple[str, str]:
    if isinstance(entry, str):
        return entry, 'asc'
    ((field, spec),) = entry.items()
    if field.startswith('_'):
        raise UnlocatableSortError(f'cannot locate under a {field} sort')
    if isinstance(spec, dict) and spec.get('missing', '_last') != '_last':
        raise UnlocatableSortError(f'cannot locate under missing={spec["missing"]!r}')
    order = spec.get('order', 'asc') if isinstance(spec, dict) else str(spec)
    return field, order


def _equal(field: str, value: Any) -> dict[str, Any]:
    if value is None:
        return {'bool': {'must_not': {'exists': {'field': field}}}}
    if isinstance(value, int | float) and not isinstance(value, bool):
        return {'range': {field: {'gte': value, 'lte': value}}}
    return {'term': {field: value}}


def _strictly_before(field: str, order: str, value: Any) -> dict[str, Any] | None:
    """Items that sort before ``value`` on ``field`` (missing values sort last)."""
    if value is None:
        return {'exists': {'field': field}}
    return {'range': {field: {'lt' if order == 'asc' else 'gt': value}}}


def _rank_clause(ranks: set[int]) -> dict[str, Any]:
    """Items whose ``vlm_confidence`` ranks (see ``VLM_CONFIDENCE_RANK_SORT``) are in ``ranks``."""
    known = list(review_sorts.VLM_CONFIDENCE_ORDER)
    should: list[dict[str, Any]] = []
    if 0 in ranks:
        should.append({'bool': {'must_not': [{'terms': {'vlm_confidence': known}}]}})
    present = [known[r - 1] for r in sorted(ranks) if r > 0]
    if present:
        should.append({'terms': {'vlm_confidence': present}})
    return {'bool': {'should': should, 'minimum_should_match': 1}}


def _source_rank(source: dict[str, Any]) -> int:
    value = source.get('vlm_confidence')
    order = review_sorts.VLM_CONFIDENCE_ORDER
    return order.index(value) + 1 if value in order else 0


def before_query(sort: list[dict[str, Any]], source: dict[str, Any]) -> dict[str, Any]:
    """Query for items sorting strictly before the doc ``source`` under ``sort``."""
    # Per sort key: (items equal to source, items strictly before source).
    keys: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for entry in sort:
        if entry == review_sorts.VLM_CONFIDENCE_RANK_SORT:
            rank = _source_rank(source)
            keys.append((_rank_clause({rank}), _rank_clause(set(range(rank))) if rank else None))
            continue
        field, order = _sort_key(entry)
        value = source.get(field)
        if isinstance(value, list):
            raise UnlocatableSortError(f'cannot locate by multi-valued field {field}')
        keys.append((_equal(field, value), _strictly_before(field, order, value)))
    alternatives: list[dict[str, Any]] = [
        {'bool': {'filter': [*(eq for eq, _b in keys[:i]), before]}}
        for i, (_eq, before) in enumerate(keys)
        if before is not None
    ]
    return {'bool': {'should': alternatives, 'minimum_should_match': 1}}


def reverse_sort(sort: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``sort`` read backwards: every order flipped and ``missing`` moved to the other end."""
    flip = {'asc': 'desc', 'desc': 'asc', '_last': '_first', '_first': '_last'}
    out: list[dict[str, Any]] = []
    for entry in sort:
        ((key, spec),) = entry.items()
        spec = copy.deepcopy(spec)
        if isinstance(spec, str):
            out.append({key: flip[spec]})
            continue
        spec['order'] = flip[spec.get('order', 'asc')]
        if 'missing' in spec:
            spec['missing'] = flip.get(spec['missing'], spec['missing'])
        out.append({key: spec})
    return out


@dataclass(frozen=True)
class ListLocation:
    """``index`` is 0-based. ``cursor_before`` starts a page at the item (``None`` for the first
    row); ``cursor_after`` resumes right after it; ``previous_id`` is the id of the item right
    before it (``None`` for the first row)."""

    index: int
    total: int
    cursor_before: str | None
    cursor_after: str
    previous_id: str | None = None
    index_capped: bool = False
    total_capped: bool = False
    total_unknown: bool = False

    def as_wire(self) -> dict[str, Any]:
        return {
            'index': self.index,
            'total': self.total,
            'cursor_before': self.cursor_before,
            'cursor_after': self.cursor_after,
        }

    def as_capped_wire(self) -> dict[str, Any]:
        """``as_wire`` with the capped-count flags of a location read from the record."""
        return {
            **self.as_wire(),
            'index_capped': self.index_capped,
            'total_capped': self.total_capped,
            'total_unknown': self.total_unknown,
        }


async def locate_item(
    opensearch: Any,
    *,
    index: str,
    query: dict[str, Any],
    sort: list[dict[str, Any]],
    sort_id: str,
    source: dict[str, Any],
    id_field: str = 'crop_id',
) -> ListLocation | None:
    """The position of the document ``source`` in ``query`` ordered by ``sort`` (which ends on the
    unique ``id_field``), or ``None`` when ``query`` does not match it.

    Raises :class:`UnlocatableSortError` for a sort a range query cannot express."""
    member = {'bool': {'filter': [query, {'term': {id_field: source[id_field]}}]}}
    own = await opensearch.search(
        index=index, body={'query': member, 'size': 1, 'sort': sort, '_source': False}
    )
    hits = own['hits']['hits']
    if not hits:
        return None
    before = {'bool': {'filter': [query, before_query(sort, source)]}}
    rank = int((await opensearch.count(index=index, body={'query': before}))['count'])
    total = int((await opensearch.count(index=index, body={'query': query}))['count'])
    cursor_before = None
    previous_id = None
    if rank:
        prev = await opensearch.search(
            index=index,
            body={'query': before, 'size': 1, 'sort': reverse_sort(sort), '_source': [id_field]},
        )
        hit = prev['hits']['hits'][0]
        cursor_before = encode_cursor(sort_id, hit['sort'])
        previous_id = str(hit['_source'][id_field])
    return ListLocation(
        index=rank,
        total=total,
        cursor_before=cursor_before,
        cursor_after=encode_cursor(sort_id, hits[0]['sort']),
        previous_id=previous_id,
    )


@dataclass(frozen=True)
class Absent:
    """The item is not in the list: no such item, or the filter leaves it out."""

    reason: Literal['not_found', 'filtered_out']


async def locate_in_record(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    sort: ObjectSort,
    crop_id: uuid.UUID,
    total: Total,
    *,
    extra: Sequence[str],
) -> ListLocation | Absent:
    """The position of ``crop_id`` in ``f`` ordered by ``sort``, read from the record: the item by
    its unique key, the rows before it counted to ``TOTAL_CAP`` (``index_capped`` when the rank
    reached it) and the row before it. Neither cursor needs the rank (P5)."""
    found = await locate_rows(session, project_id, f, scope, sort, crop_id, extra=extra)
    if not found.exists:
        return Absent('not_found')
    if found.own is None or found.before is None:
        return Absent('filtered_out')
    previous = found.previous
    return ListLocation(
        index=found.before.n,
        total=total.n,
        cursor_before=None if previous is None else cursor_for_row(sort.spec, previous),
        cursor_after=cursor_for_row(sort.spec, found.own),
        previous_id=None if previous is None else to_wire(previous['crop_id']),
        index_capped=found.before.capped or found.before.unknown,
        total_capped=total.capped,
        total_unknown=total.unknown,
    )


__all__ = [
    'Absent',
    'ListLocation',
    'UnlocatableSortError',
    'before_query',
    'locate_in_record',
    'locate_item',
    'reverse_sort',
]

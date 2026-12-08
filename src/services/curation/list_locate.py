"""Where an item sits in a sorted list, and the cursors that resume the list around it.

``before_query`` turns a sort and one document into the query for the items that sort strictly
before it, so the position is one ``count`` whatever the depth. The cursor of the page that starts
at the item is the sort values of the item before it, found by reading the same query once in the
reversed order. Every cursored list that offers a locate (`/crops`, `/review/{tab}`, `/images`)
goes through :func:`locate_item`.

* keyset paging: https://www.postgresql.org/docs/current/queries-limit.html (row-value comparison of the sort key)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.db.repos.item_reads import locate_rows
from src.domain.wire_ids import to_wire
from src.services.curation.list_cursor import cursor_for_row


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterScope
    from src.db.repos.item_reads import ObjectSort
    from src.domain.item_filter import ItemFilter
    from src.domain.list_totals import Total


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
    'locate_in_record',
]

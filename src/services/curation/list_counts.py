"""The totals a cursor-paged list pays for once.

The first page (a request with no cursor, or one minted without counts such as a locate cursor)
counts, and runs the hidden counts; every later page reads both from the cursor it was handed, so a
page costs its own read whatever the depth. The totals are therefore those of the first page for the
whole walk, which is what a scroll through one list reports anyway.

A total is exact when a summary answers it, else capped at ``TOTAL_CAP`` and unknown when the count
did not finish inside its budget (``src/db/queries/totals.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.queries.totals import count_items, exact_total
from src.db.repos.item_reads import HiddenResult, hidden_counts_rows
from src.domain.list_totals import TOTAL_CAP, Total
from src.services.curation.list_cursor import cursor_carry


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterScope, FilterSql
    from src.domain.item_filter import ItemFilter


@dataclass(frozen=True)
class CarriedCounts:
    total: Total
    hidden: HiddenResult

    def as_carry(self) -> dict[str, Any]:
        return {
            'total': self.total.n,
            'total_capped': self.total.capped,
            'total_unknown': self.total.unknown,
            'hidden': {
                'test_holdout': self.hidden.test_holdout,
                'excluded': self.hidden.excluded,
                'capped': self.hidden.capped,
            },
        }

    def hidden_wire(self) -> dict[str, Any]:
        return {
            'test_holdout': self.hidden.test_holdout,
            'excluded': self.hidden.excluded,
            'capped': self.hidden.capped,
        }


def carried_counts(cursor: str | None, *, sort_id: str) -> CarriedCounts | None:
    """The counts ``cursor`` carries, ``None`` when this page has to count.

    Raises :class:`~src.services.curation.list_cursor.CursorError` for a foreign cursor."""
    if cursor is None:
        return None
    carry = cursor_carry(cursor, sort_id=sort_id)
    if carry is None:
        return None
    try:
        hidden = dict(carry['hidden'])
        return CarriedCounts(
            total=Total(
                int(carry['total']),
                capped=bool(carry['total_capped']),
                unknown=bool(carry['total_unknown']),
            ),
            hidden=HiddenResult(
                int(hidden['test_holdout']), int(hidden['excluded']), bool(hidden['capped'])
            ),
        )
    except (KeyError, TypeError, ValueError):
        return None


async def list_total(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    where: FilterSql,
    *,
    include_test: bool,
    include_excluded: bool,
    extra_filter: Sequence[str] = (),
) -> Total:
    """The total of a list: a summary sum when the filter is summary keys, else a capped count.
    ``where`` is the filter with the list's visibility, as the page reads it. ``extra_filter`` are
    the conjuncts the list adds beyond its filter fields (a queue's own predicate); a summary
    cannot answer them, so a list with any is counted."""
    exact = (
        None
        if extra_filter
        else await exact_total(
            session,
            f,
            scope,
            project_id=project_id,
            holdout=None if include_test else False,
            excluded=None if include_excluded else False,
        )
    )
    if exact is not None:
        return exact
    return await count_items(session, project_id, where, cap=TOTAL_CAP)


async def first_page_totals(
    session: AsyncSession,
    project_id: uuid.UUID,
    f: ItemFilter,
    scope: FilterScope,
    where: FilterSql,
    *,
    include_test: bool,
    include_excluded: bool,
    extra_filter: Sequence[str] = (),
) -> CarriedCounts:
    """What a first page counts: its total and what the list hides (both under ``extra_filter``)."""
    total = await list_total(
        session,
        project_id,
        f,
        scope,
        where,
        include_test=include_test,
        include_excluded=include_excluded,
        extra_filter=extra_filter,
    )
    hidden = await hidden_counts_rows(
        session,
        project_id,
        f,
        scope,
        include_test=include_test,
        include_excluded=include_excluded,
        extra_filter=extra_filter,
    )
    return CarriedCounts(total, hidden)


__all__: Sequence[str] = [
    'CarriedCounts',
    'carried_counts',
    'first_page_totals',
    'list_total',
]

"""Totals and hidden counts are paid once, on the first page, then ride in the cursor."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

import pytest

from curation.crops_route_fakes import counts, record
from src.db.queries.item_filter import FilterScope
from src.db.repos.item_reads import ObjectSort, PageRows
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.services.curation import crop_listing
from src.services.curation.list_counts import carried_counts
from src.services.curation.list_cursor import encode_cursor


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

PROJECT = uuid.UUID(int=1)
NOW_ISO = '2026-01-01T00:00:00.000000+00:00'


def test_counts_ride_in_the_cursor_and_come_back_equal() -> None:
    carried = counts(Total(10_000, capped=True), holdout=3, excluded=1, capped=True)
    cursor = encode_cursor('updated_at:desc', [NOW_ISO, 'a' * 32], carried.as_carry())
    assert carried_counts(cursor, sort_id='updated_at:desc') == carried
    unknown = counts(Total.not_counted())
    cursor = encode_cursor('updated_at:desc', [NOW_ISO, 'a' * 32], unknown.as_carry())
    assert carried_counts(cursor, sort_id='updated_at:desc') == unknown


@pytest.mark.parametrize(
    'carry', [None, {}, {'total': 5}, {'total': 'x', 'hidden': {}}, {'total': 5, 'hidden': 3}]
)
def test_a_cursor_without_usable_counts_counts_for_itself(carry: dict[str, Any] | None) -> None:
    cursor = encode_cursor('updated_at:desc', [NOW_ISO, 'a' * 32], carry)
    assert carried_counts(cursor, sort_id='updated_at:desc') is None
    assert carried_counts(None, sort_id='updated_at:desc') is None


class _Seen:
    def __init__(self) -> None:
        self.counted = 0
        self.totals_given: list[Total | None] = []


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> _Seen:
    seen = _Seen()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    async def scope(*_a: Any, **_k: Any) -> FilterScope:
        return FilterScope()

    async def first_page_totals(*_a: Any, **_k: Any) -> Any:
        seen.counted += 1
        return counts(Total.exact(23), holdout=2)

    async def page(
        _s: Any, _p: Any, _f: Any, _scope: Any, sort: ObjectSort, *, total: Total | None, **_k: Any
    ) -> PageRows:
        seen.totals_given.append(total)
        rows: list[Mapping[str, Any]] = [
            {'item_key': n, 'crop_id': uuid.UUID(int=n), 'k0': _when(), 'k1': uuid.UUID(int=n)}
            for n in (3, 2, 1)
        ]
        return PageRows(rows, 'sort')

    async def load(_s: Any, keys: Any, **_k: Any) -> list[Any]:
        return [record(k) for k in keys]

    monkeypatch.setattr(crop_listing, 'project_tx', tx)
    monkeypatch.setattr(crop_listing, 'resolve_item_scope', scope)
    monkeypatch.setattr(crop_listing, 'first_page_totals', first_page_totals)
    monkeypatch.setattr(crop_listing, 'read_item_page', page)
    monkeypatch.setattr(crop_listing, 'load_item_records', load)
    return seen


def _when() -> Any:
    import datetime as dt

    return dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


async def _page(cursor: str | None, limit: int = 2) -> crop_listing.CropPage:
    return await crop_listing.crop_page(
        cast('AsyncSession', object()),
        PROJECT,
        ItemFilter(),
        sort_id='updated_at:desc',
        include_test=False,
        include_excluded=False,
        cursor=cursor,
        limit=limit,
    )


@pytest.mark.asyncio
async def test_the_first_page_counts_once_and_later_pages_read_the_cursor(seen: _Seen) -> None:
    first = await _page(None)
    assert seen.counted == 1
    assert first.counts.total == Total.exact(23)
    assert first.next_cursor is not None
    assert [r.item_key for r in first.records] == [3, 2]
    second = await _page(first.next_cursor)
    assert seen.counted == 1
    assert second.counts == first.counts
    assert seen.totals_given[-1] == Total.exact(23)


@pytest.mark.asyncio
async def test_a_cursor_without_counts_counts_for_itself(seen: _Seen) -> None:
    bare = encode_cursor('updated_at:desc', [NOW_ISO, 'a' * 32])
    page = await _page(bare)
    assert seen.counted == 1
    assert page.counts.total == Total.exact(23)

"""A region page never serves a number its count did not finish (15b section 8 step 4).

The trigram form reads at most 10,001 candidate items; a page built from a full candidate list shows
the matches among them, so a total over it would undercount and is served unknown.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.queries.item_filter import FilterScope
from src.domain.item_filter import ItemFilter
from src.domain.region_text import BoxTextQuery
from src.services.curation import region_box_page
from src.services.curation.region_box_page import BoxQuery, RegionRowPage, region_row_page
from src.services.curation.region_text_search import ResolvedBoxText


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.config.detection_profile import DetectionProfile


class _Reads:
    """What ``region_row_page`` handed to ``read_box_page``."""

    def __init__(self) -> None:
        self.totals_unknown: bool | None = None


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> _Reads:
    seen = _Reads()

    @asynccontextmanager
    async def no_tx(*_a: Any) -> AsyncIterator[None]:
        yield

    async def resolve(*_a: Any) -> FilterScope:
        return FilterScope()

    async def read(*_a: Any, **kw: Any) -> RegionRowPage:
        seen.totals_unknown = kw.get('totals_unknown')
        return cast('RegionRowPage', None)

    monkeypatch.setattr(region_box_page, 'project_tx', no_tx)
    monkeypatch.setattr(region_box_page, 'resolve_scope', resolve)
    monkeypatch.setattr(region_box_page, 'read_box_page', read)
    return seen


async def _page(**kw: Any) -> None:
    await region_row_page(
        cast('Any', object()),
        uuid.UUID(int=1),
        kw.pop('item_filter', ItemFilter()),
        kw.pop('box', BoxQuery()),
        cast('DetectionProfile', object()),
        status=None,
        verified=None,
        include_test=False,
        cursor=None,
        limit=50,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('capped', 'expected'), [(True, True), (False, False)], ids=['capped', 'complete']
)
async def test_a_box_text_whose_candidates_reached_the_cap_makes_the_totals_unknown(
    monkeypatch: pytest.MonkeyPatch, reads: _Reads, capped: bool, expected: bool
) -> None:
    async def resolve(*_a: Any) -> ResolvedBoxText:
        return ResolvedBoxText(BoxTextQuery(folds=('ABC',)), total_unknown=capped)

    monkeypatch.setattr(region_box_page, 'resolve_box_text', resolve)

    await _page(box=BoxQuery(text='abc', text_match='fuzzy'))

    assert reads.totals_unknown is expected


@pytest.mark.asyncio
async def test_a_filter_region_text_whose_candidates_reached_the_cap_makes_the_totals_unknown(
    monkeypatch: pytest.MonkeyPatch, reads: _Reads
) -> None:
    async def with_text(
        _s: Any, _p: Any, _f: Any, scope: FilterScope, _profile: Any
    ) -> tuple[FilterScope, ResolvedBoxText]:
        resolved = ResolvedBoxText(BoxTextQuery(folds=('ABC',)), total_unknown=True)
        return replace(scope, box_text=resolved.query), resolved

    monkeypatch.setattr(region_box_page, 'scope_with_box_text', with_text)

    await _page(item_filter=ItemFilter(region_text='abc', region_text_match='fuzzy'))

    assert reads.totals_unknown is True


@pytest.mark.asyncio
async def test_a_page_with_no_text_counts_normally(reads: _Reads) -> None:
    await _page()

    assert reads.totals_unknown is False


@pytest.mark.asyncio
async def test_an_unknown_total_is_not_counted_and_is_served_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.queries.item_filter import FilterSql
    from src.db.queries.item_filter.boxes import BoxPageFilter

    async def column(*_a: Any) -> list[Any]:
        return []

    async def records(*_a: Any) -> list[Any]:
        return []

    async def never(*_a: Any, **_k: Any) -> None:
        pytest.fail('a total that is served unknown is not counted')

    monkeypatch.setattr(region_box_page, '_column', column)
    monkeypatch.setattr(region_box_page, 'load_item_records', records)
    monkeypatch.setattr(region_box_page, 'count_items', never)

    page = await region_box_page.read_box_page(
        cast('Any', object()),
        uuid.UUID(int=1),
        BoxPageFilter(),
        FilterSql('', {}),
        item_level=False,
        cursor=None,
        limit=50,
        totals_unknown=True,
    )

    assert (page.total.unknown, page.total_rows.unknown) == (True, True)

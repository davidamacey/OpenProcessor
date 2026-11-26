"""A search with a filter and no words or example lists the photos the filter selects, in timeline
order; with nothing at all it answers no photos. The reads are stubbed; the statements are the
timeline's own (``test_timeline.py``)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.queries.library_filter.objects import LibraryScope
from src.domain.list_totals import Total
from src.schemas.curation.library_organise import (
    NeighboursQuery,
    PhotoNeighbours,
    PhotoTile,
    sample,
)
from src.schemas.curation.library_search import SearchQuery
from src.services.library import search


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


PROJECT = uuid.uuid4()
SESSION = cast('Any', None)
ENCODER = search.TextEncoder(lambda: None, None)
PLACE = ['country:PT']


@asynccontextmanager
async def _tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield


def _stub_listing(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def scope_for(*_a: Any) -> Any:
        return LibraryScope(project_id=PROJECT, location_policy='store')

    async def count(_s: Any, _scope: Any, spec: Any) -> Total:
        seen['count_spec'] = spec
        return Total.exact(2)

    async def page_keys(_s: Any, _scope: Any, spec: Any, **kw: Any) -> Any:
        seen['page_spec'] = spec
        seen['page_kw'] = kw
        return search.query.Page([7, 5], 'next-page')

    async def keyed_tiles_for(_s: Any, _scope: Any, keys: list[int]) -> Any:
        seen['tile_keys'] = keys
        return [(k, PhotoTile(**sample(PhotoTile))) for k in keys]

    monkeypatch.setattr(search, 'project_tx', _tx)
    monkeypatch.setattr(search.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(search.query, 'count', count)
    monkeypatch.setattr(search.query, 'page_keys', page_keys)
    monkeypatch.setattr(search, 'keyed_tiles_for', keyed_tiles_for)
    return seen


@pytest.mark.asyncio
async def test_a_filter_alone_lists_the_photos_it_selects_in_timeline_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _stub_listing(monkeypatch)
    got = await search.search_library(SESSION, PROJECT, SearchQuery(place=PLACE, limit=2), ENCODER)
    assert seen['tile_keys'] == [7, 5]
    assert seen['page_spec'].order == 'taken'
    assert seen['page_spec'].filter.place == tuple(PLACE)
    assert seen['page_kw']['limit'] == 2
    assert len(got.photos) == 2
    assert (got.total, got.next_cursor, got.query_echo) == (2, 'next-page', '')


@pytest.mark.asyncio
async def test_a_filter_alone_lists_with_the_timelines_defaults_so_it_matches_the_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _stub_listing(monkeypatch)
    await search.search_library(SESSION, PROJECT, SearchQuery(place=PLACE), ENCODER)
    assert seen['count_spec'].filter.collapse_stacks is True
    assert seen['page_spec'].filter.collapse_stacks is True
    asked = SearchQuery(place=PLACE, collapse_stacks=False)
    await search.search_library(SESSION, PROJECT, asked, ENCODER)
    assert seen['page_spec'].filter.collapse_stacks is False


@pytest.mark.asyncio
async def test_nothing_at_all_answers_no_photos(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _stub_listing(monkeypatch)
    got = await search.search_library(SESSION, PROJECT, SearchQuery(), ENCODER)
    assert 'page_spec' not in seen
    assert (got.photos, got.total, got.next_cursor) == ([], 0, None)


@pytest.mark.asyncio
async def test_a_filter_alone_steps_through_the_timeline_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def timeline_neighbours(_s: Any, _p: Any, image_id: str, q: Any) -> PhotoNeighbours:
        seen['q'] = q
        return PhotoNeighbours(
            previous_image_id=None, next_image_id=image_id, position=0, total=3, total_capped=False
        )

    monkeypatch.setattr(search.timeline, 'neighbours', timeline_neighbours)
    q = NeighboursQuery(context='search', place=PLACE, order='added')
    got = await search.search_neighbours(SESSION, PROJECT, 'abc', q, ENCODER)
    assert got.position == 0
    assert (seen['q'].context, seen['q'].order, seen['q'].place) == ('timeline', 'added', PLACE)


@pytest.mark.asyncio
async def test_no_filter_and_no_words_has_no_neighbours(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scope_for(*_a: Any) -> Any:
        return LibraryScope(project_id=PROJECT, location_policy='store')

    async def photo_key(*_a: Any) -> int:
        return 1

    monkeypatch.setattr(search, 'project_tx', _tx)
    monkeypatch.setattr(search.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(search.timeline, 'photo_key', photo_key)
    got = await search.search_neighbours(
        SESSION, PROJECT, 'abc', NeighboursQuery(context='search'), ENCODER
    )
    assert (got.previous_image_id, got.next_image_id, got.position, got.total) == (
        None,
        None,
        None,
        0,
    )

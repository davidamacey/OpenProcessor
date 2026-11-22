"""``GET /crops`` filtered by the text of a box: ``region_text`` (exact, fuzzy, fragment) and the
exact text of another box (``same_text_as``, read into ``region_text`` first).

The filter reaches the record only through :func:`resolve_item_scope`, which resolves the text under
the active region profile (a neutral one here) before the page statement reads it. The box rows
are those of ``test_region_row_pages``: the plate sits on one box of two items.
"""

from __future__ import annotations

from typing import Any

import pytest
from _box_text_world import PLATE, copy_texts, seed_box_world

from src.db.session import async_session_factory
from src.domain.item_filter import ItemFilter
from src.services.curation.crop_listing import crop_page
from src.services.curation.region_text_search import same_text_key


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def world(pg_env: Any) -> tuple[Any, Any, list[int]]:
    return seed_box_world(pg_env)


async def _records(project: Any, **filter_fields: Any) -> list[Any]:
    async with async_session_factory()() as session:
        page = await crop_page(
            session,
            project,
            ItemFilter(**filter_fields),
            sort_id='updated_at:desc',
            include_test=False,
            include_excluded=False,
            cursor=None,
            limit=50,
        )
    return page.records


async def _items(project: Any, **filter_fields: Any) -> set[int]:
    return {r.item_key for r in await _records(project, **filter_fields)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('text', 'match'), [(PLATE, 'exact'), ('ABC-1235', 'fuzzy'), ('C12', 'fragment')]
)
async def test_region_text_finds_the_items_with_a_box_reading_it(
    world: Any, text: str, match: str
) -> None:
    _pg, project, k = world
    await copy_texts(project, k)

    assert await _items(project, region_text=text, region_text_match=match) == {k[1], k[4]}


@pytest.mark.asyncio
async def test_region_text_that_no_box_reads_finds_nothing(world: Any) -> None:
    _pg, project, k = world
    await copy_texts(project, k)

    assert await _items(project, region_text='ZZZ-0000') == set()


@pytest.mark.asyncio
async def test_the_text_of_another_box_finds_the_items_sharing_it(world: Any) -> None:
    _pg, project, k = world
    await copy_texts(project, k)
    (record,) = [r for r in await _records(project, region_text=PLATE) if r.item_key == k[1]]
    async with async_session_factory()() as session:
        key = await same_text_key(session, project, f'{record.crop_id.hex}:b2')

    assert await _items(project, region_text=key, region_text_match='exact') == {k[1], k[4]}

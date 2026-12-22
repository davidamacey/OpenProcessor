"""A stored memory after the location policy was tightened, against a real PostgreSQL (pending the wave run): the
generator's title and chapter titles lose the place, and a title a person typed stays."""

from __future__ import annotations

from typing import Any

import pytest
from _exclusion_worlds import _sql
from _memories_world import bound, build, meanings_off, memory_keys, small_profile

from src.db.session import async_session_factory
from src.schemas.curation.library_create import MemoriesQuery, Memory, MemoryPatch
from src.services.library.memories import detail, edits, retitle


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

PLACED = 'Trip to Sintra, Portugal, June 2019'


@pytest.fixture(autouse=True)
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


async def _only_memory(world: dict[str, Any]) -> Memory:
    async with async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
    async with async_session_factory()() as session:
        return await detail.get_memory(session, world['project'], page.memories[0].memory_id)


def _base_titles(world: dict[str, Any], key: int) -> set[str]:
    """The generator's title of the memory and of its chapters."""
    rows = _sql(
        world['pg'],
        'SELECT machine_name FROM entities WHERE entity_key = %s '
        'UNION ALL SELECT title FROM memory_chapters WHERE entity_key = %s',
        key,
        key,
    )
    return {r[0] for r in rows}


def _title_as_a_trip(world: dict[str, Any], key: int) -> None:
    """The memory as an earlier build under ``store`` titled it: a trip with its town."""
    pg, placed = world['pg'], PLACED
    _sql(pg, "UPDATE memory_details SET kind = 'trip' WHERE entity_key = %s RETURNING 1", key)
    _sql(pg, 'UPDATE entities SET machine_name = %s WHERE entity_key = %s RETURNING 1', placed, key)
    _sql(pg, 'UPDATE memory_chapters SET title = %s WHERE entity_key = %s RETURNING 1', placed, key)


@pytest.mark.parametrize('typed', [None, 'Our June'])
async def test_a_stored_memory_loses_the_town_and_keeps_a_typed_title(
    world: dict[str, Any], typed: str | None
) -> None:
    async with bound(world):
        await build(world, 'on_this_day')
        (key,) = memory_keys(world)
        _title_as_a_trip(world, key)
        memory = await _only_memory(world)
        await edits.patch_memory(
            world['project'],
            memory.memory_id,
            MemoryPatch(
                **({} if typed is None else {'title': typed}),
                state='saved',
                expected_revision=memory.revision,
            ),
        )
        assert await retitle.forget_places(world['project']) == 1
        after = await _only_memory(world)

    assert after.title == (typed or 'Trip, June 2019')
    assert not any('Sintra' in title for title in _base_titles(world, key))

"""The counts the inference API serves for the built-in ``core`` library leave out a photo a hide
rule covers: ``/query/stats`` and ``/duplicates/stats`` drop it from the photos and its face from
the faces (database tests, pending the wave run)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces
from test_core_exclusions import _hide_june_first, _shown

from src.services import core_duplicates, core_query


pytestmark = pytest.mark.db


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    return new_people_world(pg)


def _counts(world: PeopleWorld) -> tuple[dict[str, int], int]:
    async def read(session: Any) -> tuple[dict[str, int], int]:
        stats = await core_query.index_stats(session)
        duplicates = await core_duplicates.stats(session)
        return {i.name: i.doc_count for i in stats.indexes}, duplicates.total_images

    with world.bound():
        return world.run(read)


def test_the_core_stats_leave_out_a_hidden_photo_and_its_face(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_sizes(*_a: Any) -> tuple[int, int, int, int]:
        return 0, 0, 0, 0

    monkeypatch.setattr(core_query, '_sizes', no_sizes)
    hidden, kept = world.photo(1), world.photo(2)
    put_faces(world, [(look(0), 1), (look(1), 2)])
    for key in (hidden, kept):
        _shown(world, key, 'stop sign')
    world.sql(
        "UPDATE photo_state SET taken_local = '2019-06-01 12:00' WHERE photo_key = %s", hidden
    )
    before, before_duplicates = _counts(world)
    asyncio.run(_hide_june_first(world))
    after, after_duplicates = _counts(world)
    assert before[core_query.GLOBAL] - after[core_query.GLOBAL] == 1
    assert before[core_query.FACES] - after[core_query.FACES] == 1
    assert before_duplicates - after_duplicates == 1

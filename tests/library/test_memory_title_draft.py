"""The facts a phone writes a title draft from, and the use of that draft (database tier, pending the wave run).

The facts are the towns, the named people and the season of the memory's own photos as the person may see them
now; using a draft is the person's own ``memory_edit``, which the library's undo takes back.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _exclusion_worlds import _analyser, _sql
from _memories_world import bound, build, meanings_off, small_profile

from src.db.session import async_session_factory
from src.schemas.curation.admin_settings import PhoneSettings as PhoneSection
from src.schemas.curation.library_create import MemoriesQuery, Memory
from src.schemas.curation.phone_titles import TitleDraftBatch, TitleDraftItem
from src.services.library import operations
from src.services.library.memories import detail
from src.services.phone import titles


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


def _device(world: dict[str, Any]) -> str:
    device_id = str(uuid.uuid4())
    _sql(
        world['pg'],
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, '
        "os_version, app_version) VALUES (%s, %s, gen_random_uuid(), 'phone', 'ios', '26.1', '1.0')",
        world['project'],
        device_id,
    )
    return device_id


async def _only_memory(world: dict[str, Any]) -> Memory:
    async with async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
    assert len(page.memories) == 1
    async with async_session_factory()() as session:
        return await detail.get_memory(session, world['project'], page.memories[0].memory_id)


async def test_the_facts_hold_the_towns_the_named_people_and_the_season_of_the_memory(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await build(world, 'on_this_day')
        memory = await _only_memory(world)
        geocoder = _analyser(world['pg'], 'geocoder')
        for i, (key, town) in enumerate(
            zip(world['keys'][:5], ['Lisbon'] * 4 + ['Sintra'], strict=True)
        ):
            _sql(
                world['pg'],
                'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, '
                "country_code, admin1, locality) VALUES (%s, %s, %s, %s, 'PT', '14', %s)",
                key, world['project'], geocoder, 2267057 + (i == 4), town,
            )  # fmt: skip
        page = await titles.requests(world['project'], _device(world), None, None, PhoneSection())
    (request,) = page.items
    assert request.memory_id == memory.memory_id
    assert request.facts.places == ['Lisbon', 'Sintra']
    assert request.facts.people == ['Ana', 'Bo']
    assert request.facts.season == 'summer'


async def test_using_a_draft_sets_the_title_as_the_persons_edit_and_undo_brings_the_old_one_back(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await build(world, 'on_this_day')
        before = await _only_memory(world)
        device_id = _device(world)
        item = TitleDraftItem(
            memory_id=before.memory_id, facts_revision=before.revision, draft='A week in June'
        )
        answer = await titles.store(
            world['project'],
            TitleDraftBatch(device_id=device_id, items=[item]),
            None,
            PhoneSection(),
        )
        assert answer.stored == 1
        used = await titles.use(world['project'], before.memory_id)
        assert used.title == 'A week in June'
        async with async_session_factory()() as session:
            listed = await operations.list_operations(
                session, world['project'], cursor=None, limit=10
            )
        newest = next(o for o in listed.operations if o.kind == 'memory_edit')
        await operations.undo_operation(world['project'], newest.op_id)
        after = await _only_memory(world)
    assert after.title == before.title
    assert after.title_source == before.title_source

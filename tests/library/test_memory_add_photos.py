"""A person adds photos to a memory (database tier, pending the wave run).

The photo is a ``human`` member and passes the second rule of ``eligibility.py``: a screenshot or a document
stays, because they chose it; a photo of a blocked person, a trashed or an archived one never does. A machine
member that is a utility photo is still never served. The photo survives a rebuild and a refresh, and the
candidates read lists what a memory could take, newest first, paged, never a member.

The period memory June 1 to 5 of the eight-photo library is the memory; its photos are keys 0 to 4.
"""

from __future__ import annotations

from typing import Any

import pytest
from _exclusion_worlds import _sql, create_person_rule
from _library_gf_seed import library_project
from _memories_world import NOW, bound, build, days, meanings_off, small_profile

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_memory_reads as eligible_reads
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_create import MemoriesQuery, Memory, MemoryPhotosRemoveRequest
from src.schemas.curation.library_today import MemoryPhotosAddRequest
from src.services.library import operations, timelines
from src.services.library.memories import builder, detail, edits
from src.services.library.memories.eligibility import eligibility


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

JUNE_FIRST_TO_FIFTH = days((1, 5))


@pytest.fixture(autouse=True)
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


def _mark_utility(world: dict[str, Any], key: int) -> None:
    _sql(world['pg'], 'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s', key)


async def _memory(world: dict[str, Any]) -> Memory:
    async with async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
    assert len(page.memories) == 1
    async with async_session_factory()() as session:
        return await detail.get_memory(session, world['project'], page.memories[0].memory_id)


def _photos(memory: Memory) -> set[str]:
    return {p.image_id for chapter in memory.chapters for p in chapter.photos}


async def _add(world: dict[str, Any], memory: Memory, *keys: int) -> Memory:
    ids = [world['ids'][k] for k in keys]
    return await edits.add_photos(
        world['project'], memory.memory_id, MemoryPhotosAddRequest(image_ids=ids)
    )


async def _kinds(world: dict[str, Any]) -> list[str]:
    async with async_session_factory()() as session:
        listed = await operations.list_operations(session, world['project'], cursor=None, limit=50)
    return [o.kind for o in listed.operations]


async def test_an_added_screenshot_is_served_and_a_second_add_writes_nothing(
    world: dict[str, Any],
) -> None:
    shot = world['keys'][3]
    _mark_utility(world, shot)
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        before = await _memory(world)
        assert world['ids'][shot] not in _photos(before)
        assert before.n_added == 0

        added = await _add(world, before, shot)
        assert world['ids'][shot] in _photos(added)
        assert added.n_added == 1
        n_ops = (await _kinds(world)).count('memory_photos_add')
        assert n_ops == 1

        again = await _add(world, added, shot)
        assert again.n_added == 1
        assert (await _kinds(world)).count('memory_photos_add') == 1


async def test_removing_an_added_photo_and_adding_it_again_brings_it_back_and_undo_takes_it_out(
    world: dict[str, Any],
) -> None:
    shot = world['keys'][3]
    _mark_utility(world, shot)
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        memory = await _add(world, await _memory(world), shot)
        gone = await edits.remove_photos(
            world['project'],
            memory.memory_id,
            MemoryPhotosRemoveRequest(image_ids=[world['ids'][shot]]),
        )
        assert world['ids'][shot] not in _photos(gone)
        back = await _add(world, gone, shot)
        assert world['ids'][shot] in _photos(back)

        newest = next(o for o in await _list(world) if o.kind == 'memory_photos_add')
        await operations.undo_operation(world['project'], newest.op_id)
        assert world['ids'][shot] not in _photos(await _memory(world))


async def _list(world: dict[str, Any]) -> list[Any]:
    async with async_session_factory()() as session:
        listed = await operations.list_operations(session, world['project'], cursor=None, limit=50)
    return list(listed.operations)


async def test_an_added_photo_survives_a_rebuild_and_a_refresh(world: dict[str, Any]) -> None:
    shot = world['keys'][3]
    _mark_utility(world, shot)
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        memory = await _add(world, await _memory(world), shot)
        await build(
            world, 'period', JUNE_FIRST_TO_FIFTH
        )  # a suggested memory is rebuilt every night
        assert world['ids'][shot] in _photos(await _memory(world))
        subject = 'period:month:2019-06-01'
        assert await builder.refresh_one(
            world['project'],
            'period',
            JUNE_FIRST_TO_FIFTH,
            subject,
            loaded=None,
            now=NOW,
        )
        again = await _memory(world)
        assert again.memory_id == memory.memory_id
        assert world['ids'][shot] in _photos(again)


async def test_a_machine_member_that_became_a_utility_photo_is_still_never_served(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        member = world['keys'][2]
        assert world['ids'][member] in _photos(await _memory(world))
        _mark_utility(world, member)
        assert world['ids'][member] not in _photos(await _memory(world))


async def test_an_added_photo_of_a_blocked_person_trashed_or_archived_is_not_served_anywhere(
    world: dict[str, Any],
) -> None:
    ana, trashed, archived = world['keys'][0], world['keys'][2], world['keys'][4]
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        memory = await _memory(world)
        await create_person_rule(world, 'block')
        for key in (ana, trashed, archived):
            memory = await _add(world, memory, key)
        _sql(world['pg'], 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', trashed)
        _sql(world['pg'], 'UPDATE photo_state SET archived = true WHERE photo_key = %s', archived)
        served = await _memory(world)
        for key in (ana, trashed, archived):
            assert world['ids'][key] not in _photos(served)

        async with async_session_factory()() as session:
            e = await eligibility(session, world['project'])
        entity = _sql(
            world['pg'],
            'SELECT entity_key FROM memory_details WHERE project_id = %s',
            world['project'],
        )[0][0]
        async with async_session_factory()() as session, project_tx(session, world['project']):
            kept = await timelines.eligible_photo_keys(
                session, world['project'], e, [ana, trashed, archived], entity
            )
            counted = await eligible_reads.eligible_counts(
                session, world['project'], [entity], e.member_where, e.params
            )
        assert kept == set()
        # keys 0 and 1 are Ana's (blocked), 2 is trashed and 4 archived: only key 3 is left
        assert counted[entity] == 1


async def test_an_added_screenshot_is_in_the_timeline_and_the_renders_member_check(
    world: dict[str, Any],
) -> None:
    shot = world['keys'][3]
    _mark_utility(world, shot)
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        memory = await _add(world, await _memory(world), shot)
        async with async_session_factory()() as session:
            served = await timelines.get_timeline(session, world['project'], memory.memory_id)
        assert world['ids'][shot] in {i.image_id for i in served.timeline.items}

        entity = _sql(
            world['pg'],
            'SELECT entity_key FROM memory_details WHERE project_id = %s',
            world['project'],
        )[0][0]
        (render,) = _sql(
            world['pg'],
            'INSERT INTO renders (project_id, memory_entity_key, timeline, preset, status, n_photos) '
            "VALUES (%s, %s, '{}', 'landscape_1080p', 'done', 2) RETURNING render_key",
            world['project'], entity,
        )[0]  # fmt: skip
        _sql(
            world['pg'],
            'INSERT INTO render_members (render_key, photo_key, project_id) '
            'SELECT %s, k, %s FROM unnest(%s::bigint[]) AS t(k)',
            render, world['project'], [shot, world['keys'][1]],
        )  # fmt: skip
        async with async_session_factory()() as session:
            e = await eligibility(session, world['project'])
        async with async_session_factory()() as session, project_tx(session, world['project']):
            ok = await eligible_reads.eligible_render_members(
                session, world['project'], [render], e.member_where, e.params
            )
        assert ok == {render: {shot, world['keys'][1]}}


async def test_the_candidates_are_the_photos_of_the_period_that_the_memory_does_not_hold(
    world: dict[str, Any],
) -> None:
    first, second = world['keys'][3], world['keys'][2]
    _mark_utility(world, first)
    _mark_utility(world, second)
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        memory = await _memory(world)
        async with async_session_factory()() as session:
            page = await detail.candidates(session, world['project'], memory.memory_id, None, 1)
        assert [p.image_id for p in page.photos] == [world['ids'][first]]
        assert page.photos[0].mark is not None  # a utility photo carries the served mark
        assert page.next_cursor is not None
        async with async_session_factory()() as session:
            rest = await detail.candidates(
                session,
                world['project'],
                memory.memory_id,
                page.next_cursor,
                5,
            )
        assert [p.image_id for p in rest.photos] == [world['ids'][second]]
        assert rest.next_cursor is None

        await _add(world, memory, first)
        async with async_session_factory()() as session:
            after = await detail.candidates(session, world['project'], memory.memory_id, None, 5)
        assert [p.image_id for p in after.photos] == [
            world['ids'][second]
        ]  # a member is never listed


async def test_a_candidate_is_never_a_photo_a_person_could_not_add(
    world: dict[str, Any],
) -> None:
    blocked, trashed = world['keys'][0], world['keys'][4]
    _mark_utility(world, blocked)
    _mark_utility(world, trashed)
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        memory = await _memory(world)
        await create_person_rule(world, 'block')
        _sql(world['pg'], 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', trashed)
        async with async_session_factory()() as session:
            page = await detail.candidates(session, world['project'], memory.memory_id, None, 10)
        assert page.photos == []


async def test_another_library_neither_reads_the_candidates_nor_adds_to_the_memory(
    world: dict[str, Any],
) -> None:
    other = library_project(world['pg'], 'other')
    async with bound(world):
        await build(world, 'period', JUNE_FIRST_TO_FIFTH)
        memory = await _memory(world)
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError):
            await detail.candidates(session, other, memory.memory_id, None, 10)
    with pytest.raises(RequestRejectedError):
        await edits.add_photos(
            other,
            memory.memory_id,
            MemoryPhotosAddRequest(image_ids=[world['ids'][world['keys'][3]]]),
        )


async def test_a_memory_of_no_one_period_is_read_by_the_days_of_its_members(
    world: dict[str, Any],
) -> None:
    other_day = world['keys'][7]  # June 8: outside the days of the memory of this day (June 1 to 7)
    _mark_utility(world, other_day)
    async with bound(world):
        await build(world, 'on_this_day')
        memory = await _memory(world)
        async with async_session_factory()() as session:
            assert (
                await detail.candidates(session, world['project'], memory.memory_id, None, 5)
            ).photos == []
        _sql(
            world['pg'],
            "UPDATE photo_state SET taken_local = TIMESTAMP '2019-06-01 15:00' WHERE photo_key = %s",
            other_day,
        )  # now on a day of the memory
        async with async_session_factory()() as session:
            page = await detail.candidates(session, world['project'], memory.memory_id, None, 5)
        assert [p.image_id for p in page.photos] == [world['ids'][other_day]]
        assert page.photos[0].mark is not None

"""What no memory may hold, against a database (pending the wave run).

One scenario for each rule: a blocked person, a receipt (a utility photo), a photo not yet processed, a
trashed photo, a photo whose faces are not yet assigned to people, and a rule added after the build. The
pool of a candidate is read through the eligibility conjuncts only, and a served memory applies them
again, so a rule added today removes the photo from a memory made yesterday.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from _exclusion_worlds import _analyser, _face, _sql, add_june_photo, create_person_rule
from _memories_world import bound, build, meanings_off, small_profile

from src.db.repos import library_memory_reads as reads
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_create import MemoriesQuery
from src.services.library import timelines
from src.services.library.memories import detail
from src.services.library.memories.eligibility import eligibility


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

_JUNE_FIRST = dt.datetime.combine(dt.date(2019, 6, 1), dt.time.min)
JUNE = [(_JUNE_FIRST, _JUNE_FIRST + dt.timedelta(days=30))]


async def pool(world: dict[str, Any]) -> set[int]:
    """The photos of June 2019 a memory may hold now."""
    async with async_session_factory()() as session:
        e = await eligibility(session, world['project'])
    async with async_session_factory()() as session, project_tx(session, world['project']):
        keys = await reads.photos_in_ranges(session, world['project'], JUNE, e.where, e.params, 100)
    return set(keys)


@pytest.fixture(autouse=True)
def _meanings_off(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)


async def test_every_photo_of_the_world_is_eligible_before_a_rule_or_a_change(
    world: dict[str, Any],
) -> None:
    assert await pool(world) == set(world['keys'])


async def test_a_blocked_person_leaves_every_photo_of_theirs_even_a_suggested_one(
    world: dict[str, Any],
) -> None:
    ana_assigned, ana_suggested, bo = world['keys'][:3]
    await create_person_rule(world, 'block')
    left = await pool(world)
    assert ana_assigned not in left
    assert ana_suggested not in left
    assert bo in left


async def test_a_photo_that_is_not_processed_yet_is_not_eligible(world: dict[str, Any]) -> None:
    fresh = await add_june_photo(world, 9)  # its two face ledger rows are pending
    assert fresh not in await pool(world)


async def test_a_photo_whose_faces_wait_for_their_people_is_not_eligible(
    world: dict[str, Any],
) -> None:
    pg, project = world['pg'], world['project']
    waiting = await add_june_photo(world, 10)
    ((person,),) = _sql(
        pg,
        "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'person' LIMIT 1",
        project,
    )
    _face(pg, project, waiting, _analyser(pg, 'face_detector'), person, 'suggested')
    _sql(
        pg,
        "UPDATE analysis_ledger SET state = 'done' WHERE photo_key = %s AND kind = 'face_detector'",
        waiting,
    )
    assert waiting not in await pool(world)  # the grouping has not seen it
    _sql(
        pg,
        "UPDATE analysis_ledger SET state = 'done' WHERE photo_key = %s AND kind = 'face_grouping'",
        waiting,
    )
    assert waiting in await pool(world)


async def test_a_trashed_photo_is_not_eligible(world: dict[str, Any]) -> None:
    trashed = world['keys'][3]
    _sql(world['pg'], 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', trashed)
    left = await pool(world)
    assert trashed not in left
    assert left == set(world['keys']) - {trashed}


def _a_receipt(world: dict[str, Any], receipt: int) -> int:
    """A ``utility`` meaning that holds ``receipt``; the meanings analyser's key."""
    pg, project = world['pg'], world['project']
    analyser = _analyser(pg, 'meanings')
    ((meaning,),) = _sql(
        pg,
        "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'meaning', %s) "
        'RETURNING entity_key',
        project,
        analyser,
    )
    _sql(
        pg,
        'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, active, '
        "document_revision) VALUES (%s, %s, 'utility', 'photo', true, 1)",
        meaning,
        project,
    )
    _sql(
        pg,
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "VALUES (%s, %s, 'photo', %s, 'machine')",
        meaning,
        project,
        receipt,
    )
    return analyser


def _meanings_have_seen_every_photo(world: dict[str, Any], analyser: int) -> None:
    _sql(
        world['pg'],
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT photo_key, project_id, 'meanings', %s, 'done' FROM photos WHERE project_id = %s",
        analyser,
        world['project'],
    )


async def test_a_receipt_is_not_eligible_and_a_photo_the_meanings_have_not_seen_waits(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch, on=True)
    receipt = world['keys'][4]
    analyser = _a_receipt(world, receipt)
    assert await pool(world) == set()  # the meanings build has seen none of them yet
    _meanings_have_seen_every_photo(world, analyser)
    assert await pool(world) == set(world['keys']) - {receipt}


async def test_a_memory_whose_photos_are_all_ineligible_is_neither_listed_nor_counted(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    small_profile(monkeypatch)
    async with bound(world):
        await build(world, 'on_this_day')
        async with async_session_factory()() as session:
            before = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
        assert before.total == len(before.memories) == 1
        _sql(
            world['pg'],
            'UPDATE photo_state SET archived = true WHERE project_id = %s',
            world['project'],
        )
        async with async_session_factory()() as session:
            after = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
        assert after.memories == []
        assert (after.total, after.total_capped) == (0, False)


async def test_a_receipt_and_an_archived_photo_are_left_out_of_the_served_timeline(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    small_profile(monkeypatch)
    by_id = {image_id: key for key, image_id in world['ids'].items()}
    async with bound(world):
        await build(world, 'on_this_day')
        async with async_session_factory()() as session:
            listed = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
        memory_id = listed.memories[0].memory_id
        async with async_session_factory()() as session:
            before = await timelines.get_timeline(session, world['project'], memory_id)
        shots = [by_id[i.image_id] for i in before.timeline.items]
        assert len(shots) >= 3
        receipt, archived = shots[1], shots[2]

        meanings_off(monkeypatch, on=True)
        _meanings_have_seen_every_photo(world, _a_receipt(world, receipt))
        _sql(world['pg'], 'UPDATE photo_state SET archived = true WHERE photo_key = %s', archived)

        async with async_session_factory()() as session:
            after = await timelines.get_timeline(session, world['project'], memory_id)
        left = [by_id[i.image_id] for i in after.timeline.items]
        assert receipt not in left
        assert archived not in left
        assert left == [k for k in shots if k not in (receipt, archived)]


async def test_a_rule_added_after_the_build_removes_the_photo_from_the_served_memory(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    small_profile(monkeypatch)
    ana = world['ids'][world['keys'][0]]
    async with bound(world):
        await build(world, 'on_this_day')
        async with async_session_factory()() as session:
            before = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
        assert [m.photo_count for m in before.memories] == [7]
        async with async_session_factory()() as session:
            memory = await detail.get_memory(
                session, world['project'], before.memories[0].memory_id
            )
        assert ana in [p.image_id for c in memory.chapters for p in c.photos]

        await create_person_rule(world, 'block')  # Ana: the first two photos

        async with async_session_factory()() as session:
            after = await detail.get_memory(session, world['project'], before.memories[0].memory_id)
        shown = [p.image_id for c in after.chapters for p in c.photos]
        assert ana not in shown
        assert len(shown) == 5
        async with async_session_factory()() as session:
            listed = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
        assert [m.photo_count for m in listed.memories] == [5]

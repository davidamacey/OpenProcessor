"""``GET {L}/today`` and ``POST {L}/memories/{memory_id}/opened`` against a database (pending the wave run).

The eight-photo library with stored memories and the daily pick run for a day: the answer for a day with picks,
with none yet (the day before's) and for an empty library; a rule added after the pick leaves the memory out
at once; the birthday of a person under a ``block`` or a ``hide`` rule is not served; the read issues no
write; an open writes only on the row of a memory picked today.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from typing import Any

import pytest
from _exclusion_worlds import _sql, create_person_rule
from _memories_world import bound, meanings_off
from _today_world import pick_profile, seed_memory

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.schemas.curation.library_today import Today
from src.services.library import settings as library_settings, today as today_service
from src.services.library.memories import surfacing


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

DAY = dt.date(2026, 6, 20)
NOON = dt.datetime.combine(DAY, dt.time(12), tzinfo=dt.UTC)


class Clock:
    now = NOON


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """The library's day is the one the test says: ``local_today`` reads it through ``local_moment``."""
    clock = Clock()
    real = library_settings.local_moment

    async def moment(session: Any, project: uuid.UUID, now: dt.datetime | None = None) -> Any:
        return await real(session, project, now or clock.now)

    monkeypatch.setattr(library_settings, 'local_moment', moment)
    return clock


@pytest.fixture(autouse=True)
def _library(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    meanings_off(monkeypatch)
    pick_profile(monkeypatch)


def wire(entity_hex: str) -> str:
    return str(uuid.UUID(entity_hex))


async def read(world: dict[str, Any]) -> Today:
    async with bound(world), async_session_factory()() as session:
        return await today_service.get_today(session, world['project'])


async def pick(world: dict[str, Any], day: dt.date = DAY) -> int:
    async with bound(world):
        return await surfacing.pick_day(world['project'], day)


def person_key(world: dict[str, Any], person: str) -> int:
    return int(
        _sql(world['pg'], 'SELECT entity_key FROM entities WHERE entity_id = %s', world[person])[0][
            0
        ]
    )


def birth(world: dict[str, Any], person: str, year: int) -> None:
    _sql(
        world['pg'],
        'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day, birth_year) '
        'VALUES (%s, %s, %s, %s, %s)',
        person_key(world, person),
        world['project'],
        DAY.month,
        DAY.day,
        year,
    )


def three(world: dict[str, Any]) -> tuple[str, str]:
    """A memory of Ana's two photos and one of three photos of nobody the rules name."""
    keys = world['keys']
    _a, ana = seed_memory(world, 'trip', dt.date(2020, 1, 1), dt.date(2020, 1, 3), keys[:2])
    _b, other = seed_memory(world, 'event', dt.date(2020, 2, 1), dt.date(2020, 2, 3), keys[4:7])
    return wire(ana), wire(other)


async def test_the_answer_for_an_empty_library(world: dict[str, Any]) -> None:
    got = await read(world)
    assert got.day == DAY
    assert got.memories == []
    assert got.birthdays == []
    assert got.album_suggestions == []
    assert got.collecting is None


async def test_the_picks_of_the_day_each_with_its_reason(world: dict[str, Any]) -> None:
    ana, other = three(world)
    assert await pick(world) == 2
    got = await read(world)
    assert {m.memory.memory_id for m in got.memories} == {ana, other}
    for m in got.memories:
        assert (m.reason_kind, m.reason, m.years) == ('new', 'New', None)
        assert m.memory.surfaced is not None
        assert m.memory.surfaced.value == 'New'
        assert m.memory.photo_count in {2, 3}
        assert m.memory.is_new


async def test_with_no_pick_yet_the_day_before_is_served_and_nothing_older(
    world: dict[str, Any], clock: Clock
) -> None:
    three(world)
    await pick(world)
    clock.now = NOON + dt.timedelta(days=1)
    assert len((await read(world)).memories) == 2
    clock.now = NOON + dt.timedelta(days=2)
    assert (await read(world)).memories == []


async def test_a_rule_added_after_the_pick_leaves_the_memory_out_at_once(
    world: dict[str, Any],
) -> None:
    ana, other = three(world)
    await pick(world)
    assert len((await read(world)).memories) == 2
    await create_person_rule(world, 'block')
    assert [m.memory.memory_id for m in (await read(world)).memories] == [other]
    assert ana not in {m.memory.memory_id for m in (await read(world)).memories}


async def test_the_card_counts_the_photos_the_person_added_like_the_list_does(
    world: dict[str, Any],
) -> None:
    """Two machine photos and a screenshot the person added: the Today card says three, as the list and the
    detail do; a memory of nothing but an added screenshot is still on Today."""
    keys = world['keys']
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = ANY(%s)',
        keys[2:4],
    )
    _k, mixed = seed_memory(
        world, 'trip', dt.date(2020, 1, 1), dt.date(2020, 1, 3), keys[:2], added=[keys[2]]
    )
    _k, only = seed_memory(
        world, 'event', dt.date(2020, 2, 1), dt.date(2020, 2, 3), [], added=[keys[3]]
    )
    assert await pick(world) == 2
    got = {m.memory.memory_id: m.memory.photo_count for m in (await read(world)).memories}
    assert got == {wire(mixed): 3, wire(only): 1}


async def test_a_memory_dismissed_since_the_pick_is_left_out(world: dict[str, Any]) -> None:
    ana, other = three(world)
    await pick(world)
    _sql(
        world['pg'],
        "UPDATE entity_state SET state = 'dismissed' FROM entities e WHERE e.entity_key = entity_state.entity_key "
        'AND e.entity_id = %s',
        uuid.UUID(ana),
    )
    assert [m.memory.memory_id for m in (await read(world)).memories] == [other]


async def test_the_newest_draft_is_still_collecting(world: dict[str, Any]) -> None:
    keys = world['keys']
    seed_memory(world, 'trip', dt.date(2026, 6, 1), dt.date(2026, 6, 18), keys[4:7], stage='draft')
    _k, gone = seed_memory(
        world,
        'event',
        dt.date(2026, 6, 10),
        dt.date(2026, 6, 19),
        keys[4:7],
        stage='draft',
        state='dismissed',
    )
    got = await read(world)
    assert got.collecting is not None
    assert got.collecting.stage == 'draft'
    assert got.collecting.memory_id != wire(gone)
    assert got.memories == []


async def test_the_birthdays_of_the_day_with_the_age_they_reach(world: dict[str, Any]) -> None:
    birth(world, 'ana', 2013)
    birth(world, 'bo', 1990)
    got = await read(world)
    assert [(b.name, b.turns, b.label) for b in got.birthdays] == [
        ('Ana', 13, 'Ana turns 13'),
        ('Bo', 36, 'Bo turns 36'),
    ]


@pytest.mark.parametrize('level', ['block', 'hide'])
async def test_the_birthday_of_a_person_under_a_rule_is_not_served(
    world: dict[str, Any], level: str
) -> None:
    birth(world, 'ana', 2013)
    birth(world, 'bo', 1990)
    await create_person_rule(world, level)
    assert [b.name for b in (await read(world)).birthdays] == ['Bo']


async def test_the_read_issues_no_write(world: dict[str, Any]) -> None:
    from sqlalchemy import event

    three(world)
    birth(world, 'bo', 1990)
    await pick(world)
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        seen.append(statement)

    async with bound(world), async_session_factory()() as session:
        engine = session.get_bind()
        event.listen(engine, 'before_cursor_execute', record)
        try:
            got = await today_service.get_today(session, world['project'])
        finally:
            event.remove(engine, 'before_cursor_execute', record)
    assert got.memories
    assert seen
    writes = [s for s in seen if re.match(r'\s*(INSERT|UPDATE|DELETE)\b', s, re.IGNORECASE)]
    assert writes == []
    assert all(m.memory.is_new for m in got.memories)


async def test_opening_a_memory_shown_today_records_it(world: dict[str, Any]) -> None:
    ana, other = three(world)
    await pick(world)
    async with bound(world), async_session_factory()() as session:
        await today_service.mark_opened(session, world['project'], other)
    opened = _sql(
        world['pg'],
        'SELECT e.entity_id, s.opened_at FROM memory_surfaced s JOIN entities e ON e.entity_key = s.entity_key '
        'WHERE s.project_id = %s ORDER BY s.slot',
        world['project'],
    )
    assert {str(r[0]): r[1] is not None for r in opened} == {ana: False, other: True}


async def test_opening_a_memory_that_was_not_picked_writes_nothing(world: dict[str, Any]) -> None:
    _ana, other = three(world)
    async with bound(world), async_session_factory()() as session:
        await today_service.mark_opened(session, world['project'], other)
    rows = _sql(
        world['pg'], 'SELECT count(*) FROM memory_surfaced WHERE project_id = %s', world['project']
    )
    assert rows[0][0] == 0


async def test_only_the_row_of_today_takes_an_open(world: dict[str, Any], clock: Clock) -> None:
    _ana, other = three(world)
    await pick(world)
    clock.now = NOON + dt.timedelta(days=1)  # yesterday's pick is served, but today has no row
    async with bound(world), async_session_factory()() as session:
        await today_service.mark_opened(session, world['project'], other)
    opened = _sql(
        world['pg'],
        'SELECT count(*) FROM memory_surfaced WHERE project_id = %s AND opened_at IS NOT NULL',
        world['project'],
    )
    assert opened[0][0] == 0


async def test_an_id_that_is_not_a_memory_id_answers_404(world: dict[str, Any]) -> None:
    async with bound(world), async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as raised:
            await today_service.mark_opened(session, world['project'], 'not-an-id')
    assert raised.value.status_code == 404

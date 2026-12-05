"""The daily pick against a database (pending the wave run; needs PostgreSQL 18).

A catalogue of stored memories written into the eight-photo library; ``pick_day`` runs for each of 1,100
days in a row, as the nightly build would. What every day must keep: at most ``max_new_per_day`` rows, never
two of one kind, no memory twice inside ``shown_days`` whatever its reason, and almost every anniversary of the
ready trips shown inside its window. A day is picked once even when two pickers run together, a memory that
was shown survives the clean-up that would delete it, and a draft, a dismissed memory or one whose photos a
rule hides is never picked.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import itertools
import sys
from pathlib import Path
from typing import Any

import pytest
from _today_world import pick_profile, seed_memory, surfaced_rows


# the library tier's worlds live in tests/library
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))

from _exclusion_worlds import _sql, create_person_rule, make_world  # path set on the line above
from _memories_world import bound, meanings_off

from src.services.library.memories import cleanup, surfacing


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

SIM_START = dt.date(2021, 1, 1)
DAYS = 1_100
SHOWN_DAYS = 30
MAX_NEW = 3
ANNIVERSARY_YEARS = (1, 2, 5, 10)
WINDOW = 14


@pytest.fixture
def world(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    meanings_off(monkeypatch)
    return make_world(pg)


def trio(world: dict[str, Any], i: int) -> list[int]:
    keys = world['keys']
    return [keys[(i + j) % len(keys)] for j in range(3)]


def terms(i: int) -> dict[str, float]:
    return {
        'size': 1.0 + (i % 7) * 0.3,
        'people': 0.0,
        'novelty': 0.0,
        'occasion': 0.0,
        'quality': 0.5,
        'anniversary': 0.0,
        'recently_shown': 0.0,
        'show_less': 0.0,
    }


def catalogue(world: dict[str, Any]) -> dict[int, tuple[dt.date, int]]:
    """Sixty ready memories; the twelve trips that come back (``{key: (the anniversary day, the years)}``)."""
    back: dict[int, tuple[dt.date, int]] = {}
    for i in range(12):
        mark = SIM_START + dt.timedelta(days=150 + 40 * i)
        years = ANNIVERSARY_YEARS[i % 4]
        end = mark.replace(year=mark.year - years)
        key, _id = seed_memory(
            world, 'trip', end - dt.timedelta(days=3), end, trio(world, i), terms=terms(i)
        )
        back[key] = (mark, years)
    plan = [
        ('trip', 8),
        ('event', 15),
        ('holiday', 8),
        ('birthday', 8),
        ('calendar', 4),
        ('period', 5),
    ]
    n = 12
    for kind, count in plan:
        for j in range(count):
            end = SIM_START - dt.timedelta(days=400 + 37 * j + 11 * n)
            seed_memory(
                world, kind, end - dt.timedelta(days=2), end, trio(world, n), terms=terms(n)
            )
            n += 1
    assert n == 60
    return back


async def simulate(world: dict[str, Any], first: dt.date, days: int) -> None:
    async with bound(world):
        for i in range(days):
            await surfacing.pick_day(world['project'], first + dt.timedelta(days=i))


def kinds_of(world: dict[str, Any]) -> dict[int, str]:
    return {
        r[0]: r[1]
        for r in _sql(
            world['pg'],
            'SELECT entity_key, kind FROM memory_details WHERE project_id = %s',
            world['project'],
        )
    }


async def test_a_thousand_days_keep_every_rule_of_the_pick(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pick_profile(monkeypatch)
    back = catalogue(world)
    await simulate(world, SIM_START, DAYS)
    rows = surfaced_rows(world)
    kinds = kinds_of(world)
    assert rows
    by_day: dict[dt.date, list[int]] = {}
    by_memory: dict[int, list[dt.date]] = {}
    for day, key, _slot, _reason, _years in rows:
        by_day.setdefault(day, []).append(key)
        by_memory.setdefault(key, []).append(day)
    for day, picked in by_day.items():
        assert len(picked) <= MAX_NEW, day
        assert len({kinds[k] for k in picked}) == len(picked), f'two of one kind on {day}'
    for key, days in by_memory.items():
        for before, after in itertools.pairwise(days):
            assert (after - before).days >= SHOWN_DAYS, (
                f'memory {key} shown on {before} and {after}'
            )
    shown = {(day, key): reason for day, key, _s, reason, _y in rows}
    hit = 0
    for key, (mark, _years) in back.items():
        window = [mark + dt.timedelta(days=d) for d in range(-WINDOW, WINDOW + 1)]
        if any(shown.get((d, key)) == 'anniversary' for d in window):
            hit += 1
    assert hit / len(back) >= 0.90, (
        f'{hit} of {len(back)} anniversaries were shown inside their window'
    )
    assert {r[3] for r in rows} >= {'new', 'anniversary'}


async def test_the_reason_and_the_years_are_recorded(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pick_profile(monkeypatch)
    day = dt.date(2026, 6, 20)
    five = dt.date(2021, 6, 18)
    key, _id = seed_memory(world, 'trip', five - dt.timedelta(days=3), five, trio(world, 0))
    await simulate(world, day, 1)
    assert surfaced_rows(world) == [(day, key, 0, 'anniversary', 5)]


async def test_a_day_is_picked_once(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    pick_profile(monkeypatch)
    for i, kind in enumerate(['trip', 'event', 'holiday', 'calendar']):
        seed_memory(world, kind, SIM_START, SIM_START, trio(world, i), terms=terms(i))
    day = dt.date(2026, 6, 20)
    async with bound(world):
        assert await surfacing.pick_day(world['project'], day) == MAX_NEW
        first = surfaced_rows(world)
        assert await surfacing.pick_day(world['project'], day) == 0
    assert surfaced_rows(world) == first


async def test_two_pickers_at_once_write_one_set_of_rows(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pick_profile(monkeypatch)
    for i, kind in enumerate(['trip', 'event', 'holiday', 'calendar', 'period']):
        seed_memory(world, kind, SIM_START, SIM_START, trio(world, i), terms=terms(i))
    day = dt.date(2026, 6, 20)
    async with bound(world), asyncio.TaskGroup() as group:
        tasks = [group.create_task(surfacing.pick_day(world['project'], day)) for _ in range(3)]
    written = sorted(t.result() for t in tasks)
    assert written == [0, 0, MAX_NEW]
    assert len(surfaced_rows(world)) == MAX_NEW


async def test_the_photos_of_the_picks_are_marked_shown(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pick_profile(monkeypatch)
    photos = trio(world, 0)
    seed_memory(world, 'trip', SIM_START, SIM_START, photos)
    await simulate(world, dt.date(2026, 6, 20), 1)
    rows = _sql(
        world['pg'],
        'SELECT photo_key, shown_count FROM photo_exposure WHERE project_id = %s ORDER BY photo_key',
        world['project'],
    )
    assert [r[0] for r in rows] == sorted(photos)
    assert {r[1] for r in rows} == {1}


async def test_a_draft_a_dismissed_memory_and_one_the_rules_hide_are_never_picked(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pick_profile(monkeypatch)
    keys = world['keys']
    seed_memory(world, 'trip', SIM_START, SIM_START, trio(world, 0), stage='draft')
    seed_memory(world, 'event', SIM_START, SIM_START, trio(world, 1), state='dismissed')
    blocked, _id = seed_memory(world, 'holiday', SIM_START, SIM_START, keys[:2])  # Ana's two photos
    shown, _id = seed_memory(world, 'calendar', SIM_START, SIM_START, trio(world, 3))
    await create_person_rule(world, 'block')
    await simulate(world, dt.date(2026, 6, 20), 1)
    picked = {r[1] for r in surfaced_rows(world)}
    assert picked == {shown}
    assert blocked not in picked


async def test_a_memory_whose_only_photos_the_person_added_can_be_picked(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pick reads members through the one member rule: a screenshot the person added counts, a machine
    member that is one does not."""
    pick_profile(monkeypatch)
    keys = world['keys']
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = ANY(%s)',
        keys[3:5],
    )
    own, _id = seed_memory(world, 'trip', SIM_START, SIM_START, [], added=[keys[3]])
    machine, _id = seed_memory(world, 'event', SIM_START, SIM_START, [keys[4]])
    await simulate(world, dt.date(2026, 6, 20), 1)
    assert {r[1] for r in surfaced_rows(world)} == {own}
    assert machine not in {r[1] for r in surfaced_rows(world)}


async def test_a_memory_that_shares_most_of_its_photos_with_a_better_one_waits(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pick_profile(monkeypatch, max_overlap=0.5)
    best, _id = seed_memory(world, 'trip', SIM_START, SIM_START, trio(world, 0), terms=terms(6))
    seed_memory(world, 'event', SIM_START, SIM_START, trio(world, 0), terms=terms(0))
    apart, _id = seed_memory(world, 'holiday', SIM_START, SIM_START, trio(world, 4), terms=terms(0))
    await simulate(world, dt.date(2026, 6, 20), 1)
    assert {r[1] for r in surfaced_rows(world)} == {best, apart}


async def test_a_memory_that_was_shown_survives_the_clean_up_that_deletes_the_others(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pick_profile(monkeypatch)
    for i, kind in enumerate(['trip', 'event', 'holiday', 'calendar', 'period']):
        seed_memory(world, kind, SIM_START, SIM_START, trio(world, i), terms=terms(i))
    day = dt.date(2026, 6, 20)
    kinds = ['trip', 'event', 'holiday', 'calendar', 'period']
    at = dt.datetime.combine(day, dt.time(3), tzinfo=dt.UTC)
    async with bound(world):
        control = await cleanup.clean_memories(world['project'], kinds, [], now=at)
        assert sum(control.counts.values()) == 5  # with nothing shown, every one of them is cleaned
    for i, kind in enumerate(kinds):
        seed_memory(world, kind, SIM_START, SIM_START, trio(world, i), terms=terms(i))
    async with bound(world):
        await surfacing.pick_day(world['project'], day)
        shown = {r[1] for r in surfaced_rows(world)}
        assert len(shown) == MAX_NEW
        gone = await cleanup.clean_memories(world['project'], kinds, [], now=at)
    assert sum(gone.counts.values()) == 5 - MAX_NEW
    assert set(kinds_of(world)) == shown

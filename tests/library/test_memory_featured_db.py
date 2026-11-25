"""The featured photos against a database (pending the wave run): the eight photos of June 2019 of the
exclusion world, a day in 2020. Six are picked a day, none that was shown in the last 90 days, never a
photo of a blocked person or a receipt, and the strip applies the rules again when it is read.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from _exclusion_worlds import _sql, create_person_rule
from _memories_world import bound, meanings_off
from test_memory_eligibility_db import _a_receipt, _meanings_have_seen_every_photo

from src.db.session import async_session_factory
from src.services.library.memories import featured


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

DAY = dt.date(2020, 6, 4)


@pytest.fixture(autouse=True)
def _meanings_off(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)


def _picked(world: dict[str, Any], day: dt.date) -> set[int]:
    rows = _sql(
        world['pg'],
        'SELECT photo_key FROM featured_log WHERE project_id = %s AND featured_on = %s',
        world['project'],
        day,
    )
    return {r[0] for r in rows}


async def _build(world: dict[str, Any], day: dt.date) -> int:
    async with bound(world):
        return await featured.build_day(world['project'], day)


async def _strip(world: dict[str, Any], day: dt.date) -> list[str]:
    async with bound(world), async_session_factory()() as session:
        got = await featured.get_featured(session, world['project'], day)
    return [p.image_id for p in got.photos]


async def test_six_of_the_eight_photos_are_featured_on_a_day(world: dict[str, Any]) -> None:
    assert await _build(world, DAY) == 6
    assert len(_picked(world, DAY)) == 6
    assert _picked(world, DAY) <= set(world['keys'])


async def test_a_day_is_picked_once(world: dict[str, Any]) -> None:
    await _build(world, DAY)
    first = _picked(world, DAY)
    assert await _build(world, DAY) == 0
    assert _picked(world, DAY) == first


async def test_no_photo_is_featured_again_within_90_days_and_one_is_after(
    world: dict[str, Any],
) -> None:
    await _build(world, DAY)
    first = _picked(world, DAY)
    assert await _build(world, DAY + dt.timedelta(days=1)) == 2
    second = _picked(world, DAY + dt.timedelta(days=1))
    assert not first & second
    assert await _build(world, DAY + dt.timedelta(days=2)) == 0  # all eight were shown lately
    later = DAY + dt.timedelta(days=91)  # the first day left the 90-day window; the second did not
    assert await _build(world, later) == 6
    assert not _picked(world, later) & second


async def test_a_blocked_person_is_never_featured(world: dict[str, Any]) -> None:
    ana_assigned, ana_suggested = world['keys'][:2]
    await create_person_rule(world, 'block')
    await _build(world, DAY)
    shown = _picked(world, DAY)
    assert shown
    assert not shown & {ana_assigned, ana_suggested}


async def test_a_receipt_is_never_featured(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch, on=True)
    receipt = world['keys'][4]
    _meanings_have_seen_every_photo(world, _a_receipt(world, receipt))
    await _build(world, DAY)
    shown = _picked(world, DAY)
    assert len(shown) == 6
    assert receipt not in shown


async def test_a_photo_the_meanings_have_not_seen_is_not_featured(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch, on=True)
    _a_receipt(world, world['keys'][4])  # meanings are on, and no photo has been seen yet
    assert await _build(world, DAY) == 0


async def test_a_photo_taken_this_year_is_not_featured(world: dict[str, Any]) -> None:
    assert await _build(world, dt.date(2019, 12, 31)) == 0  # June 2019 is not an earlier year


async def test_a_rule_added_after_the_pick_removes_the_photo_from_the_strip(
    world: dict[str, Any],
) -> None:
    await _build(world, DAY)
    before = await _strip(world, DAY)
    assert len(before) == 6
    await create_person_rule(world, 'block')
    after = await _strip(world, DAY)
    ana = {world['ids'][k] for k in world['keys'][:2]}
    assert not ana & set(after)
    assert set(after) < set(before)


async def test_a_hide_rule_added_after_the_pick_removes_the_photo_from_the_strip(
    world: dict[str, Any],
) -> None:
    await _build(world, DAY)
    before = await _strip(world, DAY)
    assert len(before) == 6
    await create_person_rule(world, 'hide')
    after = await _strip(world, DAY)
    assert world['ids'][world['keys'][0]] not in after
    assert set(after) < set(before)


async def test_a_trashed_photo_leaves_the_strip(world: dict[str, Any]) -> None:
    await _build(world, DAY)
    victim = next(iter(_picked(world, DAY)))
    _sql(world['pg'], 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', victim)
    assert world['ids'][victim] not in await _strip(world, DAY)

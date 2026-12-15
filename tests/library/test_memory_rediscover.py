"""Rediscover: once a week, good photos at least two years old that nobody has seen for a year.

The statement that finds the unseen photos is ``photo_exposure.unseen_candidates`` (its plan and its rows are
in ``tests/db/test_exposure_plans.py``); these tests prove what the producer asks of it and what it makes of
the answer without a database, and the database tests (pending the wave run) prove the week, the exclusions
and the exposure end to end.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import Any

import pytest
from _exclusion_worlds import _sql, create_person_rule
from _memories_world import bound, meanings_off

from src.db.repos import photo_exposure
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.memories_profile import CandidateMinimums, MemoriesProfileBody, Rediscover
from src.services.library.memories import builder, rediscover
from src.services.library.memories.candidate_types import BuildContext
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


def _local(year: int, month: int, day: int, hour: int = 0) -> dt.datetime:
    """A wall clock (a photo's ``taken_local``, the library's midnight): naive on purpose."""
    return dt.datetime.fromisoformat(f'{year:04d}-{month:02d}-{day:02d}T{hour:02d}:00:00')


PROJECT = uuid.UUID(int=5)
TODAY = dt.date(2026, 11, 27)  # ISO week 48
ELIGIBILITY = Eligibility(('s.the_rules',), {'xe0': 1})


@dataclass
class Library:
    """Stands for the database: the oldest photo, the unseen answer, and what the statement was asked."""

    first_taken: dt.datetime | None = field(default_factory=lambda: _local(2015, 3, 1, 12))
    unseen: tuple[int, ...] = tuple(range(1, 31))
    asked: dict[str, Any] | None = None


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Library:
    state = Library()

    async def bounds(_s: Any, _p: Any) -> tuple[dt.datetime, dt.datetime] | None:
        return None if state.first_taken is None else (state.first_taken, _local(2026, 11, 1, 0))

    async def unseen(
        _s: Any,
        _p: Any,
        before: dt.datetime,
        cutoff: dt.datetime,
        where: Any,
        params: Any,
        per_year: int,
        years: int,
    ) -> list[int]:
        state.asked = {
            'before': before,
            'cutoff': cutoff,
            'where': where,
            'params': params,
            'per_year': per_year,
            'years': years,
        }
        return list(state.unseen)

    async def facts(_s: Any, _p: Any, keys: Any) -> list[Any]:
        class Fact:
            def __init__(self, key: int) -> None:
                year = 2016 + key % 5
                self.taken_local = _local(year, 6, 1 + key % 20, 12)

        return [Fact(k) for k in keys]

    monkeypatch.setattr(rediscover.reads, 'taken_bounds', bounds)
    monkeypatch.setattr(rediscover.reads, 'photo_facts', facts)
    monkeypatch.setattr(photo_exposure, 'unseen_candidates', unseen)
    return state


def _ctx(today: dt.date = TODAY, **rediscover_settings: int) -> BuildContext:
    profile = MemoriesProfileBody(rediscover=Rediscover(**rediscover_settings))
    return BuildContext(PROJECT, profile, today, ELIGIBILITY)


def _candidates(ctx: BuildContext) -> list[Any]:
    return asyncio.run(rediscover.rediscover(fake_session(), ctx))


def test_the_statement_is_asked_for_photos_older_than_two_years_unseen_for_a_year(
    library: Library,
) -> None:
    (c,) = _candidates(_ctx())
    asked = library.asked
    assert asked is not None
    assert asked['before'] == _local(2024, 11, 27, 0)  # nothing younger than min_age_years
    assert asked['cutoff'] == dt.datetime(
        2025, 11, 27, tzinfo=dt.UTC
    )  # nothing seen inside unseen_days
    assert asked['per_year'] == 60
    assert asked['years'] == 2024 - 2015 + 1  # the years the library's photos span before that day
    assert c.n_eligible == len(library.unseen)


def test_the_eligibility_conjuncts_are_the_statements_only_filter(library: Library) -> None:
    """An excluded person's photo and a utility photo are out of every conjunct the engine builds."""
    _candidates(_ctx())
    assert library.asked is not None
    assert library.asked['where'] is ELIGIBILITY.where
    assert library.asked['params'] is ELIGIBILITY.params


def test_the_settings_of_the_profile_decide_the_ages_and_the_counts(library: Library) -> None:
    _candidates(_ctx(min_age_years=5, unseen_days=30, per_year=7))
    asked = library.asked
    assert asked is not None
    assert asked['before'] == _local(2021, 11, 27, 0)
    assert asked['cutoff'] == dt.datetime(2026, 10, 28, tzinfo=dt.UTC)
    assert asked['per_year'] == 7


def test_fewer_photos_than_the_minimum_make_no_candidate(library: Library) -> None:
    library.unseen = tuple(range(1, 12))
    assert _candidates(_ctx()) == []
    library.unseen = tuple(range(1, 13))
    assert len(_candidates(_ctx())) == 1
    assert _candidates(_ctx(min_photos=13)) == []


def test_a_library_with_no_photo_old_enough_makes_none(library: Library) -> None:
    library.first_taken = _local(2025, 1, 1, 0)
    assert _candidates(_ctx()) == []
    assert library.asked is None  # not even asked
    library.first_taken = None
    assert _candidates(_ctx()) == []


def test_a_week_is_one_subject_and_the_next_week_another(library: Library) -> None:
    monday, sunday = dt.date(2026, 11, 23), dt.date(2026, 11, 29)
    assert _candidates(_ctx(monday))[0].subject == _candidates(_ctx(sunday))[0].subject
    assert _candidates(_ctx(monday))[0].subject == 'rediscover:2026-W48'
    assert _candidates(_ctx(dt.date(2026, 11, 30)))[0].subject == 'rediscover:2026-W49'
    # the ISO year of the first days of January can be the year before
    assert rediscover.week_subject(dt.date(2027, 1, 1)) == 'rediscover:2026-W53'


def test_the_title_facts_are_the_first_and_last_year_of_the_pool(library: Library) -> None:
    (c,) = _candidates(_ctx())
    assert (c.facts['first_year'], c.facts['last_year']) == (2016, 2020)
    assert c.photo_keys == library.unseen
    assert (c.period_start.year, c.period_end.year) == (2016, 2020)


def test_a_pool_from_one_year_gives_no_last_year(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    library.unseen = tuple(range(5, 5 + 15 * 5, 5))  # key % 5 == 0: always 2016

    (c,) = _candidates(_ctx())
    assert c.facts['first_year'] == 2016
    assert 'last_year' not in c.facts


def test_the_two_february_days_of_a_common_year_do_not_break_the_age_limit() -> None:
    assert rediscover.years_before(dt.date(2028, 2, 29), 2) == dt.date(2026, 2, 28)
    assert rediscover.years_before(dt.date(2028, 2, 29), 4) == dt.date(2024, 2, 29)


# --- against a database (pending the wave run) --------------------------------------------------------

LATER = dt.datetime(2022, 6, 4, 3, 0, tzinfo=dt.UTC)
"""The library's day for the database tests: June 2019, the world's photos, is three years old."""


def _profile(monkeypatch: pytest.MonkeyPatch) -> None:
    body = MemoriesProfileBody(
        minimums=CandidateMinimums(event_moments=3), rediscover=Rediscover(min_photos=3)
    )

    async def load(*_a: Any, **_k: Any) -> MemoriesProfileBody:
        return body

    monkeypatch.setattr(builder, 'load_profile', load)


async def _build(world: dict[str, Any], now: dt.datetime = LATER) -> builder.KindResult:
    from src.services.library.memories.candidates import PRODUCERS

    return await builder.build_kind(
        world['project'],
        'rediscover',
        dict(PRODUCERS)['rediscover'],
        loaded=None,
        now=now,
        cancelled=lambda: False,
    )


def _held(world: dict[str, Any]) -> set[int]:
    return {
        r[0]
        for r in _sql(
            world['pg'],
            'SELECT m.subject_key FROM membership_state m JOIN entities e ON e.entity_key = m.entity_key '
            "WHERE e.project_id = %s AND e.kind = 'memory'",
            world['project'],
        )
    }


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_memory_of_forgotten_photos_is_made_once_a_week_and_never_holds_a_seen_one(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch)
    _profile(monkeypatch)
    keys = world['keys']
    async with bound(world):
        first = await _build(world)
        assert (first.candidates, first.created) == (1, 1)
        assert _held(world) == set(keys)

        again = await _build(world, LATER + dt.timedelta(days=1))  # the same ISO week
        assert (again.created, again.rebuilt) == (0, 1)

        next_week = await _build(world, LATER + dt.timedelta(days=7))
        assert next_week.created == 1  # another subject

        # a photo the product showed or the person opened lately is not a candidate any more
        async with async_session_factory()() as session, project_tx(session, world['project']):
            await photo_exposure.mark_shown(session, world['project'], keys[:2], LATER)
            await photo_exposure.mark_opened(session, world['project'], keys[2:3], LATER)
        week_three = await _build(world, LATER + dt.timedelta(days=14))
        assert (week_three.candidates, week_three.created) == (1, 1)
        newest = max(
            _sql(
                world['pg'],
                "SELECT d.entity_key FROM memory_details d WHERE d.project_id = %s AND d.kind = 'rediscover'",
                world['project'],
            )
        )[0]
        held = {
            r[0]
            for r in _sql(
                world['pg'],
                'SELECT subject_key FROM membership_state WHERE entity_key = %s',
                newest,
            )
        }
        assert held == set(keys[3:])

        async with async_session_factory()() as session, project_tx(session, world['project']):
            await photo_exposure.mark_shown(session, world['project'], keys[3:6], LATER)
        under = await _build(
            world, LATER + dt.timedelta(days=21)
        )  # two photos are left: under the minimum
        assert (under.candidates, under.created) == (0, 0)


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_excluded_person_and_a_utility_photo_are_never_rediscovered(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch)
    _profile(monkeypatch)
    keys = world['keys']
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s',
        keys[5],
    )
    await create_person_rule(world, 'block')  # Ana: the first two photos
    async with bound(world):
        made = await _build(world)
        assert made.created == 1
        assert _held(world) == set(keys) - {keys[0], keys[1], keys[5]}


@pytest.mark.db
@pytest.mark.asyncio
async def test_showing_the_memory_does_not_change_it_within_its_week(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch)
    _profile(monkeypatch)
    keys = world['keys']
    async with bound(world):
        await _build(world)
        async with async_session_factory()() as session, project_tx(session, world['project']):
            await photo_exposure.mark_shown(session, world['project'], keys[:5], LATER)
        again = await _build(world, LATER + dt.timedelta(days=1))
        # three photos are unseen (the minimum): the memory is rebuilt and still holds the five it showed
        assert (again.created, again.rebuilt) == (0, 1)
        assert _held(world) == set(keys)

"""The occasion memories (holiday, birthday, calendar) from stand-in reads: which candidates the producers
make, the windows they read, and what never reaches a candidate (a private entry's text). The statements
themselves are planned in ``tests/db/test_occasion_plans.py``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import library_occasion_reads as occasions
from src.domain.holidays import HolidayDay, UnknownPlaceError
from src.domain.place_names import PlaceNames
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library import settings as library_settings
from src.services.library.memories import candidates, kinds_more
from src.services.library.memories.candidate_types import BuildContext, midnight
from src.services.library.memories.eligibility import Eligibility


TODAY = dt.date(2026, 6, 4)
PROJECT = uuid.uuid4()


def ctx() -> BuildContext:
    return BuildContext(
        PROJECT,
        MemoriesProfileBody(),
        TODAY,
        Eligibility(('s.x',), {}),
        names=PlaceNames(places=True, towns=True, event_labels=True),
    )


class World:
    """Stand-ins for the reads of ``kinds_more``: what they were asked and what they answer."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.country: str | None = 'US'
        self.holidays: list[HolidayDay] = []
        self.unknown = False
        self.counts: dict[dt.datetime, int] = {}
        self.asked: list[Any] = []
        self.birthdays: list[occasions.BirthdayDay] = []
        self.matches: list[occasions.AcceptedMatch] = []
        self.entity_counts: dict[int, int] = {}
        monkeypatch.setattr(kinds_more.library_settings, 'read_values', self._values)
        monkeypatch.setattr(kinds_more.reads, 'taken_bounds', self._bounds)
        monkeypatch.setattr(kinds_more, 'holidays_in', self._holidays_in)
        monkeypatch.setattr(kinds_more.occasions, 'range_counts', self._range_counts)
        monkeypatch.setattr(kinds_more.occasions, 'birthday_days', self._birthday_days)
        monkeypatch.setattr(kinds_more.occasions, 'accepted_matches', self._accepted)
        monkeypatch.setattr(kinds_more.reads, 'eligible_counts', self._eligible_counts)

    async def _values(self, *_a: Any) -> Any:
        return library_settings.LibraryValues(holiday_country=self.country)

    async def _bounds(self, *_a: Any) -> tuple[dt.datetime, dt.datetime]:
        return dt.datetime(2019, 1, 1, tzinfo=dt.UTC), dt.datetime(2026, 5, 1, tzinfo=dt.UTC)

    def _holidays_in(self, country: str, subdivision: str | None, first: int, last: int) -> Any:
        self.asked.append(('holidays_in', country, subdivision, first, last))
        if self.unknown:
            raise UnknownPlaceError(country)
        return self.holidays

    async def _range_counts(self, _s: Any, _p: Any, ranges: Any, *_a: Any) -> list[int]:
        self.asked.append(('range_counts', list(ranges)))
        return [self.counts.get(lo, 0) for lo, _hi in ranges]

    async def _birthday_days(self, *_a: Any) -> list[occasions.BirthdayDay]:
        return self.birthdays

    async def _accepted(self, _s: Any, _p: Any, after: uuid.UUID, _limit: int) -> Any:
        return self.matches if after == occasions.NO_MATCH else []

    async def _eligible_counts(self, _s: Any, _p: Any, keys: Any, *_a: Any) -> dict[int, int]:
        return {k: self.entity_counts[k] for k in keys if k in self.entity_counts}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


def run(producer: Any) -> list[candidates.Candidate]:
    return asyncio.run(producer(SimpleNamespace(), ctx()))


def window_start(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day - dt.timedelta(days=1), dt.time.min)


def test_the_four_new_kinds_are_registered_before_the_periods() -> None:
    kinds = [kind for kind, _producer in candidates.PRODUCERS]
    assert kinds[-1] == 'period'
    assert {'holiday', 'birthday', 'calendar', 'theme'} <= set(kinds)
    assert len(kinds) == len(set(kinds))


def test_a_holiday_with_enough_photos_in_its_three_day_window_is_a_candidate(
    world: World,
) -> None:
    xmas, july = dt.date(2025, 12, 25), dt.date(2024, 7, 4)
    world.holidays = [HolidayDay(july, 'Independence Day'), HolidayDay(xmas, 'Christmas Day')]
    world.counts = {window_start(xmas): 31, window_start(july): 7}
    (found,) = run(kinds_more.holidays)
    assert found.kind == 'holiday'
    assert found.subject == 'holiday:2025:christmas day'
    assert (found.period_start, found.period_end) == (dt.date(2025, 12, 24), dt.date(2025, 12, 26))
    assert found.ranges == ((midnight(dt.date(2025, 12, 24)), midnight(dt.date(2025, 12, 27))),)
    assert found.n_eligible == 31
    assert found.facts['event'] == found.facts['holiday'] == 'Christmas Day'
    assert (found.facts['month'], found.facts['year']) == (12, 2025)
    assert found.occasion == 1.0


def test_a_holiday_that_has_not_happened_yet_is_not_offered(world: World) -> None:
    ahead = dt.date(2026, 7, 4)
    world.holidays = [HolidayDay(ahead, 'Independence Day')]
    world.counts = {window_start(ahead): 50}
    assert run(kinds_more.holidays) == []


def test_no_country_or_an_unknown_one_makes_no_holiday_memory(world: World) -> None:
    world.country = None
    assert run(kinds_more.holidays) == []
    assert not world.asked
    world.country = 'ZZ'
    world.unknown = True
    assert run(kinds_more.holidays) == []


def test_the_holidays_are_asked_for_the_years_of_the_library(world: World) -> None:
    run(kinds_more.holidays)
    assert world.asked[0] == ('holidays_in', 'US', None, 2019, 2026)


def test_a_birthday_is_made_for_each_year_with_enough_photos(world: World) -> None:
    world.birthdays = [occasions.BirthdayDay(7, 'Ana', 2, 29)]
    world.counts = {window_start(dt.date(2024, 2, 29)): 12, window_start(dt.date(2023, 2, 28)): 9}
    found = run(kinds_more.birthdays)
    assert [c.subject for c in found] == ['birthday:7:2023', 'birthday:7:2024']
    assert {c.facts['person'] for c in found} == {'Ana'}
    assert found[1].period_start == dt.date(2024, 2, 28)


def test_a_birth_year_adds_the_age_and_drops_the_years_before_the_birth(world: World) -> None:
    world.birthdays = [occasions.BirthdayDay(7, 'Ana', 3, 3, 2023)]
    world.counts = {window_start(dt.date(y, 3, 3)): 9 for y in (2022, 2023, 2024, 2025)}
    found = run(kinds_more.birthdays)
    assert [(c.subject, c.facts['age']) for c in found] == [
        ('birthday:7:2023', 0),
        ('birthday:7:2024', 1),
        ('birthday:7:2025', 2),
    ]


def test_a_birthday_without_a_year_has_no_age_fact(world: World) -> None:
    world.birthdays = [occasions.BirthdayDay(7, 'Ana', 3, 3)]
    world.counts = {window_start(dt.date(2024, 3, 3)): 9}
    (found,) = run(kinds_more.birthdays)
    assert 'age' not in found.facts


def test_a_birthday_of_a_year_with_too_few_photos_is_not_a_candidate(world: World) -> None:
    world.birthdays = [occasions.BirthdayDay(7, 'Ana', 3, 3)]
    world.counts = {window_start(dt.date(2022, 3, 3)): 7}
    assert run(kinds_more.birthdays) == []


def match(key: int, summary: str, visibility: str = 'default', entity: int = 90) -> Any:
    return occasions.AcceptedMatch(
        uuid.uuid4(),
        key,
        entity,
        summary,
        visibility,
        dt.datetime(2025, 8, 1, 10, tzinfo=dt.UTC),
        dt.datetime(2025, 8, 3, 18, tzinfo=dt.UTC),
        'Lisbon',
        False,
    )


def test_an_accepted_entry_makes_a_calendar_candidate_titled_by_its_own_words(
    world: World,
) -> None:
    world.matches = [match(5, '  Anna and Bo   wedding ')]
    world.entity_counts = {90: 40}
    (found,) = run(kinds_more.calendar_entries)
    assert found.kind == 'calendar'
    assert found.subject == 'calendar:5:90'
    assert found.entity_key == 90
    assert found.facts['calendar_title'] == 'Anna and Bo wedding'
    assert found.facts['place'] == 'Lisbon'


@pytest.mark.parametrize('visibility', ['private', 'confidential'])
def test_a_private_entrys_text_is_not_in_the_candidate(world: World, visibility: str) -> None:
    world.matches = [match(5, 'Doctor: results', visibility)]
    world.entity_counts = {90: 40}
    (found,) = run(kinds_more.calendar_entries)
    assert 'calendar_title' not in found.facts
    assert 'Doctor' not in repr(found)


def test_an_event_with_too_few_eligible_photos_makes_no_calendar_memory(world: World) -> None:
    world.matches = [match(5, 'Trip')]
    world.entity_counts = {90: 3}
    assert run(kinds_more.calendar_entries) == []


def test_a_blank_summary_gives_no_title() -> None:
    assert kinds_more.calendar_title('   ', 'default') is None
    assert (
        len(kinds_more.calendar_title('x' * 300, 'default') or '')
        == kinds_more.CALENDAR_TITLE_CHARS
    )

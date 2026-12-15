"""The month photos and the day marks of a printed calendar (lane L-SRC).

Offline: the statements are answered by small fakes. The statement of the birthdays of a set of months
(P7) has its plan test in ``tests/db/test_prints_plans.py``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _exclusion_worlds import _sql, create_person_rule, make_world
from _memories_world import bound, meanings_off

from src.db.repos import person_details
from src.db.session import async_session_factory
from src.domain import print_words
from src.domain.framing import PhotoSubject
from src.domain.memory_selection import Shot
from src.schemas.curation.library_prints import PrintRange, PrintSource
from src.services.library.people import birthdays
from src.services.library.prints import calendar_marks as marks, picks
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=12)


def _rule(kind: str, level: str, person: int | None) -> SimpleNamespace:
    return SimpleNamespace(subject_kind=kind, level=level, person_key=person)


@pytest.fixture
def left_out_world(monkeypatch: pytest.MonkeyPatch) -> list[SimpleNamespace]:
    """The enabled rules the library scope carries, and the people whose erasure runs."""
    rules: list[SimpleNamespace] = []

    async def scope(*_a: Any, **_k: Any) -> object:
        return object()

    async def forgetting(*_a: Any) -> set[int]:
        return {40}

    monkeypatch.setattr(birthdays, 'library_scope', scope)
    monkeypatch.setattr(birthdays, 'rules_of', lambda _scope: tuple(rules))
    monkeypatch.setattr(birthdays.person_faces, 'persons_under_forget', forgetting)
    return rules


def test_the_people_a_created_output_leaves_out_are_the_block_and_hide_rules_and_erasures(
    left_out_world: list[SimpleNamespace],
) -> None:
    left_out_world += [
        _rule('person', 'block', 10),
        _rule('person', 'hide', 11),
        _rule('person', 'show_less', 12),
        _rule('date', 'block', None),
        _rule('person', 'block', None),
    ]
    found = asyncio.run(birthdays.left_out_people(fake_session(), PROJECT))
    assert found == {10, 11, 40}


# --- the month photos ---------------------------------------------------------------------------

ENCODERS = [pytest.param(1024, id='pe'), pytest.param(512, id='mobileclip')]
"""The frame vector length of each image encoder: the month choice reads quality, never a vector."""
SOURCE = PrintSource(album_id='5b0e2d1a-7c4f-4e6b-9a3d-1f8c6e2b4a70')


def _shot(
    key: int, month: int, *, year: int = 2019, quality: float = 0.5, dim: int = 512, **kw: Any
) -> Shot:
    vector = np.zeros(dim, dtype=np.float32)
    vector[key % dim] = 1.0
    taken = dt.datetime.combine(dt.date(year, month, 10), dt.time(12))
    return Shot(key, taken, quality, vector=vector, **kw)


def _year_of_shots(dim: int, per_month: int = 2) -> list[Shot]:
    return [
        _shot(100 * month + i, month, quality=0.4 + 0.1 * i, dim=dim)
        for month in range(1, 13)
        for i in range(per_month)
    ]


@pytest.mark.parametrize('dim', ENCODERS)
def test_a_month_with_photos_gets_the_best_of_that_month_and_twelve_photos_are_distinct(
    dim: int,
) -> None:
    got = marks.best_per_month(_year_of_shots(dim), marks.months_of(2027, 1), {})
    assert len(got) == 12
    assert len({s.photo_key for s in got.values()}) == 12
    for (_year, month), shot in got.items():
        assert shot.taken.month == month
        assert shot.photo_key == 100 * month + 1  # the better of the month's two


def test_a_month_without_a_photo_takes_the_next_best_unused_one_never_a_photo_twice() -> None:
    shots = [_shot(1, 1, quality=0.9), _shot(2, 1, quality=0.3), _shot(3, 7, quality=0.6)]
    shots += [_shot(4, 7, quality=0.8), _shot(5, 7, quality=0.7)]
    got = marks.best_per_month(shots, marks.months_of(2027, 1), {})
    assert got[(2027, 1)].photo_key == 1
    assert got[(2027, 7)].photo_key == 4
    own = {(2027, 1), (2027, 7)}
    spare = [got[ym].photo_key for ym in marks.months_of(2027, 1) if ym in got and ym not in own]
    assert spare == [
        5,
        3,
        2,
    ]  # the unused ones, best first, in month order; the other months have none
    assert len(got) == 5


def test_a_favourite_wins_a_tie_and_a_less_weighted_photo_loses() -> None:
    shots = [
        _shot(1, 3, quality=0.7),
        _shot(2, 3, quality=0.7, favourite=True),
        _shot(3, 3, quality=0.72, weight=0.2),
    ]
    assert marks.best_per_month(shots, [(2027, 3)], {})[(2027, 3)].photo_key == 2


def _subject(*faces: tuple[float, float, float, float]) -> PhotoSubject:
    return PhotoSubject(4000, 3000, faces=faces)


def test_a_photo_whose_faces_touch_the_edge_of_the_original_loses_to_a_near_equal_one_without() -> (
    None
):
    shots = [_shot(1, 3, quality=0.80), _shot(2, 3, quality=0.72), _shot(3, 3, quality=0.60)]
    subjects = {
        1: _subject(
            (0.45, 0.3, 0.55, 0.45), (0.0, 0.3, 0.06, 0.4)
        ),  # a crowd face at the left edge
        2: _subject((0.4, 0.3, 0.5, 0.45), (0.6, 0.3, 0.7, 0.45)),
        3: _subject(),
    }
    got = marks.best_per_month(shots, [(2027, 3)], subjects)
    assert got[(2027, 3)].photo_key == 2


def test_heads_that_reach_the_top_edge_count_and_a_far_better_photo_still_wins() -> None:
    shots = [_shot(1, 1, quality=0.95), _shot(2, 1, quality=0.5)]
    subjects = {
        1: _subject((0.4, 0.2, 0.5, 0.3)),
        2: _subject((0.4, 0.01, 0.5, 0.1)),  # hair above the face is cut by the top edge
    }
    assert marks.best_per_month(shots, [(2027, 1)], subjects)[(2027, 1)].photo_key == 1
    swapped = {1: subjects[2], 2: subjects[1]}
    assert marks.best_per_month(shots, [(2027, 1)], swapped)[(2027, 1)].photo_key == 1
    close = [_shot(1, 1, quality=0.6), _shot(2, 1, quality=0.5)]
    assert marks.best_per_month(close, [(2027, 1)], swapped)[(2027, 1)].photo_key == 2


def test_a_large_face_the_original_cuts_counts_for_more_than_the_many_small_ones_beside_it() -> (
    None
):
    shots = [_shot(1, 4, quality=0.70), _shot(2, 4, quality=0.60)]
    crowd = tuple((0.05 + 0.1 * i, 0.1, 0.07 + 0.1 * i, 0.14) for i in range(4))
    subjects = {
        1: _subject((0.75, 0.2, 1.0, 0.5), *crowd),  # the main face runs off the right edge
        2: _subject((0.4, 0.3, 0.5, 0.45), (0.6, 0.3, 0.7, 0.45)),
    }
    assert marks.best_per_month(shots, [(2027, 4)], subjects)[(2027, 4)].photo_key == 2


def test_faces_pressed_against_an_edge_of_the_original_lose_to_a_near_equal_photo_with_room() -> (
    None
):
    shots = [_shot(1, 1, quality=0.65), _shot(2, 1, quality=0.60)]
    subjects = {
        1: _subject((0.4, 0.75, 0.5, 0.95)),  # chins 5% from the bottom: no crop can add room
        2: _subject((0.4, 0.3, 0.5, 0.5)),
    }
    assert marks.best_per_month(shots, [(2027, 1)], subjects)[(2027, 1)].photo_key == 2
    far_better = [_shot(1, 1, quality=0.90), _shot(2, 1, quality=0.60)]
    assert marks.best_per_month(far_better, [(2027, 1)], subjects)[(2027, 1)].photo_key == 1


def test_a_photo_with_no_known_subject_is_ranked_by_quality_alone() -> None:
    shots = [_shot(1, 5, quality=0.7), _shot(2, 5, quality=0.6)]
    assert marks.best_per_month(shots, [(2027, 5)], {})[(2027, 5)].photo_key == 1


def test_no_photo_gives_no_month_photo() -> None:
    assert marks.best_per_month([], marks.months_of(2027, 1), {}) == {}


def test_the_twelve_months_start_at_the_asked_month_and_run_into_the_next_year() -> None:
    assert marks.months_of(2027, 11) == (
        (2027, 11), (2027, 12), (2028, 1), (2028, 2), (2028, 3), (2028, 4),
        (2028, 5), (2028, 6), (2028, 7), (2028, 8), (2028, 9), (2028, 10),
    )  # fmt: skip


# --- the day marks ------------------------------------------------------------------------------


@dataclass
class Calendar:
    country: str | None = 'US'
    subdivision: str | None = None
    shots: list[Shot] = field(default_factory=list)
    people: list[Any] = field(default_factory=list)
    left_out: set[int] = field(default_factory=set)
    asked: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def calendar_world(monkeypatch: pytest.MonkeyPatch) -> Calendar:
    w = Calendar()
    patch = monkeypatch.setattr

    @asynccontextmanager
    async def tx(session: Any, _project: Any) -> AsyncIterator[Any]:
        yield session

    async def eligible_shots(*_a: Any) -> tuple[Shot, ...]:
        return tuple(w.shots)

    async def picks_of_shots(_s: Any, _p: Any, shots: Sequence[Shot]) -> list[picks.PrintPick]:
        return [
            picks.PrintPick(
                s.photo_key,
                f'img{s.photo_key}',
                PhotoSubject(4000, 3000),
                s.taken,
                0,
                '',
                None,
                False,
            )
            for s in shots
        ]

    async def read_values(*_a: Any) -> Any:
        return SimpleNamespace(holiday_country=w.country, holiday_subdivision=w.subdivision)

    async def left_out_people(*_a: Any) -> set[int]:
        return set(w.left_out)

    async def birthdays_in_months(
        _s: Any, _p: Any, months: Sequence[int], excluded: Any
    ) -> list[Any]:
        w.asked.append({'months': list(months), 'excluded': set(excluded)})
        return [r for r in w.people if r.month in months and r.person_key not in set(excluded)]

    async def photo_subjects(*_a: Any) -> dict[int, PhotoSubject]:
        return {}

    patch(marks, 'project_tx', tx)
    patch(marks, 'photo_subjects', photo_subjects)
    patch(marks, 'eligible_shots', eligible_shots)
    patch(marks, 'picks_of_shots', picks_of_shots)
    patch(marks.library_settings, 'read_values', read_values)
    patch(marks, 'left_out_people', left_out_people)
    patch(marks, 'birthdays_in_months', birthdays_in_months)
    return w


def _person(key: int, name: str, month: int, day: int, year: int | None = 1990) -> SimpleNamespace:
    return SimpleNamespace(person_key=key, name=name, month=month, day=day, year=year)


def _marks(
    year: int = 2027, start_month: int = 1, *, holidays: bool = True, birthdays: bool = True
) -> marks.CalendarMarks:
    return asyncio.run(
        marks.calendar_marks(
            fake_session(),
            PROJECT,
            SOURCE,
            year=year,
            start_month=start_month,
            with_holidays=holidays,
            with_birthdays=birthdays,
        )
    )


@pytest.mark.parametrize('dim', ENCODERS)
def test_every_month_that_has_a_photo_of_that_month_shows_one_of_it(
    calendar_world: Calendar, dim: int
) -> None:
    calendar_world.shots = _year_of_shots(dim)
    got = _marks()
    assert set(got.month_photos) == set(marks.months_of(2027, 1))
    assert len({p.photo_key for p in got.month_photos.values()}) == 12
    for (_year, month), pick in got.month_photos.items():
        assert pick.taken.month == month


def test_a_us_library_has_the_us_holidays_in_the_twelve_months(calendar_world: Calendar) -> None:
    got = _marks()
    names = {(m.day, m.text) for m in got.holidays}
    assert (dt.date(2027, 7, 4), 'Independence Day') in names
    assert (dt.date(2027, 12, 25), 'Christmas Day') in names
    assert all(d.year == 2027 for d, _ in names)
    assert got.holidays_note is None


def test_a_german_library_has_the_german_holidays(calendar_world: Calendar) -> None:
    calendar_world.country = 'DE'
    got = _marks()
    names = {(m.day, m.text) for m in got.holidays}
    assert (dt.date(2027, 10, 3), 'German Unity Day') in names
    assert not any(text == 'Independence Day' for _d, text in names)


def test_holidays_are_those_of_the_window_of_a_calendar_that_starts_late(
    calendar_world: Calendar,
) -> None:
    got = _marks(2027, 11)
    days = {m.day for m in got.holidays}
    assert dt.date(2028, 1, 1) in days
    assert dt.date(2027, 1, 1) not in days
    assert dt.date(2027, 12, 25) in days
    assert dt.date(2028, 11, 11) not in days  # Veterans Day: the window ends in October


def test_a_library_without_a_country_has_no_holiday_and_the_sentence_that_says_why(
    calendar_world: Calendar,
) -> None:
    calendar_world.country = None
    got = _marks()
    assert got.holidays == ()
    assert got.holidays_note == print_words.NO_HOLIDAY_COUNTRY
    assert 'holiday country' in print_words.NO_HOLIDAY_COUNTRY


def test_a_calendar_without_holidays_reads_no_country_and_serves_no_sentence(
    calendar_world: Calendar,
) -> None:
    calendar_world.country = None
    got = _marks(holidays=False)
    assert got.holidays == ()
    assert got.holidays_note is None


def test_the_birthdays_of_twelve_months_are_read_by_one_statement(calendar_world: Calendar) -> None:
    calendar_world.people = [_person(1, 'Ana', 3, 14), _person(2, 'Bo', 11, 2, None)]
    got = _marks()
    assert len(calendar_world.asked) == 1
    assert calendar_world.asked[0]['months'] == list(range(1, 13))
    assert [(m.day, m.text) for m in got.birthdays] == [
        (dt.date(2027, 3, 14), "Ana's birthday"),
        (dt.date(2027, 11, 2), "Bo's birthday"),
    ]


def test_a_left_out_person_has_no_birthday(calendar_world: Calendar) -> None:
    calendar_world.people = [_person(1, 'Ana', 3, 14), _person(2, 'Bo', 5, 6)]
    calendar_world.left_out = {2}
    got = _marks()
    assert calendar_world.asked[0]['excluded'] == {2}
    assert [m.text for m in got.birthdays] == ["Ana's birthday"]


def test_29_february_is_on_28_february_in_2027_and_on_29_february_in_2028(
    calendar_world: Calendar,
) -> None:
    calendar_world.people = [_person(1, 'Leap', 2, 29, 1996)]
    assert [m.day for m in _marks(2027).birthdays] == [dt.date(2027, 2, 28)]
    assert [m.day for m in _marks(2028).birthdays] == [dt.date(2028, 2, 29)]
    # a calendar from November 2027 holds February 2028
    assert [m.day for m in _marks(2027, 11).birthdays] == [dt.date(2028, 2, 29)]


def test_a_calendar_without_birthdays_asks_for_none(calendar_world: Calendar) -> None:
    calendar_world.people = [_person(1, 'Ana', 3, 14)]
    got = _marks(birthdays=False)
    assert got.birthdays == ()
    assert calendar_world.asked == []


# --- the statement of the birthdays of a set of months -------------------------------------------


class _Session:
    """Records every statement it is asked to run and answers with the rows it was given."""

    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows
        self.asked: list[tuple[Any, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> list[Any]:
        self.asked.append((statement, params))
        return self.rows


def test_the_birthdays_statement_takes_all_the_months_and_the_left_out_people_at_once() -> None:
    session = _Session(
        [
            SimpleNamespace(person_key=4, month=2, day=29, year=1996, name='Ana'),
            SimpleNamespace(person_key=7, month=5, day=6, year=None, name='Bo'),
        ]
    )
    found = asyncio.run(
        person_details.birthdays_in_months(
            fake_session(session), PROJECT, list(range(12, 0, -1)), {8, 5}
        )
    )
    assert [(b.person_key, b.month, b.day, b.year, b.name) for b in found] == [
        (4, 2, 29, 1996, 'Ana'),
        (7, 5, 6, None, 'Bo'),
    ]
    ((statement, params),) = session.asked
    assert statement is person_details.BIRTHDAYS_IN_MONTHS_SQL
    assert params == {'project': PROJECT, 'months': list(range(1, 13)), 'excluded': [5, 8]}


def test_no_months_ask_nothing() -> None:
    session = _Session([])
    assert (
        asyncio.run(person_details.birthdays_in_months(fake_session(session), PROJECT, [], set()))
        == []
    )
    assert session.asked == []


# --- against a database (pending the wave run) --------------------------------------------------


@pytest.fixture
def library(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The eight photos of June 2019 of the exclusion world, with Ana and Bo born on given days."""
    meanings_off(monkeypatch)
    world = make_world(pg)
    for person, month, day in (('ana', 3, 14), ('bo', 5, 6)):
        ((key,),) = _sql(pg, 'SELECT entity_key FROM entities WHERE entity_id = %s', world[person])
        _sql(
            pg,
            'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day) '
            'VALUES (%s, %s, %s, %s)',
            key, world['project'], month, day,
        )  # fmt: skip
    return world


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_calendar_of_a_range_has_a_photo_of_its_month_and_no_blocked_person_s_birthday(
    library: dict[str, Any],
) -> None:
    await create_person_rule(library, 'block', 'bo')
    source = PrintSource(range=PrintRange(start='2019-01-01', end='2019-12-31'))
    async with bound(library), async_session_factory()() as session:
        got = await marks.calendar_marks(
            session,
            library['project'],
            source,
            year=2027,
            start_month=1,
            with_holidays=True,
            with_birthdays=True,
        )
    assert got.month_photos[(2027, 6)].taken.month == 6
    assert len({p.photo_key for p in got.month_photos.values()}) == len(got.month_photos)
    assert [(m.day, m.text) for m in got.birthdays] == [(dt.date(2027, 3, 14), "Ana's birthday")]
    assert got.holidays == ()
    assert got.holidays_note == print_words.NO_HOLIDAY_COUNTRY  # the library has no holiday country

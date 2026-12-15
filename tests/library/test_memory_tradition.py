"""Tradition: a calendar entry that repeats becomes one memory through the years, a chapter per year.

The producer is tested without a database over a fake series read and a fake photo count (the statements are
in ``tests/db/test_tradition_plans.py``; the series and the photos against a database are at the end of this
file, pending the wave run). The rules: three years of photos make a tradition and two do not; a series linked
to a person is the birthday memory; an unlinked yearly one-day all-day series typed ``birthday`` waits for its
person, while a three-day one is a tradition; a private series is titled by the plain row.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import Any

import pytest

from src.db.repos import library_tradition_reads as series_reads
from src.domain.memory_titles import load_templates
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories import builder, title_sources, traditions
from src.services.library.memories.candidate_types import BuildContext
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=5)
TODAY = dt.date(2026, 11, 27)
ELIGIBILITY = Eligibility(('s.the_rules',), {'xe0': 1})
SERIES = (7, 'reunion@family')


def _day(year: int, month: int, day: int) -> dt.date:
    return dt.date(year, month, day)


def _all_day(
    year: int,
    *,
    days: int = 3,
    kind: str = 'default',
    person: int | None = None,
    visibility: str = 'default',
    summary: str = 'Family reunion',
    series: tuple[int, str] = SERIES,
) -> series_reads.Occurrence:
    start = _day(year, 8, 10)
    return series_reads.Occurrence(
        year * 100,
        series,
        summary,
        visibility,
        kind,
        person,
        None,
        None,
        start,
        start + dt.timedelta(days=days),
        'UTC',
    )


def _timed(year: int, month: int = 8, day: int = 10) -> series_reads.Occurrence:
    start = dt.datetime(year, month, day, 18, tzinfo=dt.UTC)
    return series_reads.Occurrence(
        year * 10000 + month * 100 + day,
        SERIES,
        'Dinner',
        'default',
        'default',
        None,
        start,
        start + dt.timedelta(hours=3),
        None,
        None,
        'UTC',
    )


@dataclass
class World:
    series: list[tuple[int, str]] = field(default_factory=lambda: [SERIES])
    looked: dict[tuple[int, str], list[series_reads.Occurrence]] = field(default_factory=dict)
    photos: int = 12
    """Eligible photos in every window, unless ``by_year`` says otherwise."""
    by_year: dict[int, int] = field(default_factory=dict)
    counted: list[Any] = field(default_factory=list)
    pages: int = 0


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> World:
    state = World()

    async def series_page(_s: Any, _p: Any, after: Any, limit: int) -> list[tuple[int, str]]:
        state.pages += 1
        return [k for k in state.series if after is None or k > after][:limit]

    async def occurrences(_s: Any, _p: Any, series: Any, **_kw: Any) -> Any:
        return {k: state.looked.get(k, []) for k in series}

    async def photo_counts(_s: Any, wheres: Any, caps: Any, params: Any) -> list[int]:
        state.counted.append((wheres, caps, params))
        found = []
        for i in range(len(wheres)):
            low = params[f'{traditions._PREFIX}lo{i}']
            found.append(state.by_year.get(low.year, state.photos))
        return found

    monkeypatch.setattr(series_reads, 'series_page', series_page)
    monkeypatch.setattr(series_reads, 'occurrences', occurrences)
    monkeypatch.setattr(traditions.calendar_albums, 'photo_counts', photo_counts)
    return state


def _produce() -> list[Any]:
    ctx = BuildContext(PROJECT, MemoriesProfileBody(), TODAY, ELIGIBILITY)
    return asyncio.run(traditions.traditions(fake_session(), ctx))


def _years(*years: int, **kw: Any) -> list[series_reads.Occurrence]:
    return [_all_day(y, **kw) for y in sorted(years, reverse=True)]


def test_three_years_of_photos_make_a_tradition_and_two_do_not(fake: World) -> None:
    fake.looked[SERIES] = _years(2022, 2023, 2024)
    (made,) = _produce()
    assert made.kind == 'tradition'
    assert made.subject == 'tradition:7:reunion@family'
    assert made.facts['calendar_title'] == 'Family reunion'
    fake.looked[SERIES] = _years(2023, 2024)
    assert _produce() == []


def test_a_year_without_enough_photos_does_not_count(fake: World) -> None:
    fake.looked[SERIES] = _years(2021, 2022, 2023, 2024)
    fake.by_year = {2021: 7, 2022: 8}  # seven photos are not enough, eight are
    (made,) = _produce()
    assert [lo.year for lo, _hi in made.ranges] == [2022, 2023, 2024]
    fake.by_year = {2021: 12, 2022: 12, 2023: 3, 2024: 3}  # two years with photos
    assert _produce() == []
    fake.by_year = {2021: 8, 2022: 8, 2023: 3, 2024: 8}
    (made,) = _produce()
    assert [lo.year for lo, _hi in made.ranges] == [2021, 2022, 2024]  # each year of it has photos


def test_a_series_that_repeats_within_a_year_needs_six_occurrences(fake: World) -> None:
    monthly = [_timed(2024, m) for m in range(6, 0, -1)]
    fake.looked[SERIES] = monthly[1:]  # five
    assert _produce() == []
    fake.looked[SERIES] = monthly  # six, all in one year
    (made,) = _produce()
    assert len(made.ranges) == 6
    assert made.facts['years'] == [2024]  # one year, said once in the subtitle


def test_only_the_newest_twelve_occurrences_are_read(fake: World) -> None:
    fake.looked[SERIES] = [_timed(2024, 12 - m % 12, 5 + m // 12) for m in range(20)]
    fake.looked[SERIES].sort(
        key=lambda o: o.start_at or dt.datetime.min.replace(tzinfo=dt.UTC), reverse=True
    )
    (made,) = _produce()
    assert len(made.ranges) == traditions.USED_OCCURRENCES


def test_a_series_linked_to_a_person_is_the_birthday_memory_never_a_tradition(
    fake: World,
) -> None:
    fake.looked[SERIES] = _years(2022, 2023, 2024, kind='birthday', days=1, person=3)
    assert _produce() == []
    fake.looked[SERIES] = _years(2022, 2023, 2024, days=3, person=3)
    assert _produce() == []


def test_an_unlinked_yearly_one_day_all_day_birthday_waits_for_its_person(fake: World) -> None:
    fake.looked[SERIES] = _years(2022, 2023, 2024, kind='birthday', days=1)
    assert _produce() == []


def test_a_yearly_timed_series_and_an_unlinked_three_day_birthday_typed_one_are_traditions(
    fake: World,
) -> None:
    fake.looked[SERIES] = [_timed(y) for y in (2024, 2023, 2022)]
    assert len(_produce()) == 1
    fake.looked[SERIES] = _years(2022, 2023, 2024, kind='birthday', days=3)
    assert len(_produce()) == 1


def test_a_private_series_has_no_title_fact_and_the_plain_row_titles_it(fake: World) -> None:
    fake.looked[SERIES] = _years(2022, 2023, 2024, visibility='private', summary='Therapy')
    (made,) = _produce()
    assert 'calendar_title' not in made.facts
    assert 'Therapy' not in str(made)
    templates = load_templates('en')
    facts = title_sources.TitleFacts(made.facts, 'plain', None, templates, 'en')
    assert asyncio.run(title_sources.title_of(made, facts)) == ('Year after year', 'template')


def test_a_public_series_is_titled_by_the_entrys_own_words(fake: World) -> None:
    fake.looked[SERIES] = _years(2022, 2023, 2024)
    (made,) = _produce()
    templates = load_templates('en')
    facts = title_sources.TitleFacts(made.facts, 'plain', None, templates, 'en')
    assert asyncio.run(title_sources.title_of(made, facts)) == ('Family reunion', 'calendar')


def test_the_pool_is_the_windows_of_the_used_occurrences_and_a_window_is_the_albums(
    fake: World,
) -> None:
    fake.looked[SERIES] = _years(2022, 2023, 2024)
    (made,) = _produce()
    first = made.ranges[0]
    # an all-day entry of three days from 10 August: its first day at 00:00 to four hours into the 13th
    assert first == (
        dt.datetime.fromisoformat('2022-08-10T00:00:00'),
        dt.datetime.fromisoformat('2022-08-13T04:00:00'),
    )
    assert made.n_eligible == 36
    assert (made.period_start, made.period_end) == (dt.date(2022, 8, 10), dt.date(2024, 8, 13))


def test_the_counts_ask_for_the_eligibility_in_every_window(fake: World) -> None:
    fake.looked[SERIES] = _years(2022, 2023, 2024)
    _produce()
    ((wheres, caps, params),) = fake.counted
    assert all('s.the_rules' in w for w in wheres)
    assert params['xe0'] == 1
    assert caps == [traditions.COUNT_CAP] * 3


def test_series_are_read_page_by_page_and_a_page_of_none_makes_none(fake: World) -> None:
    fake.series = [(1, 'a'), (2, 'b')]
    assert _produce() == []
    assert fake.pages == 1


def test_a_series_with_fewer_than_three_ended_occurrences_is_not_even_counted(
    fake: World,
) -> None:
    fake.looked[SERIES] = _years(2023, 2024)
    assert _produce() == []
    assert fake.counted == []


# --- against a database (pending the wave run) --------------------------------------------------------

NOW = dt.datetime(2026, 11, 27, 3, 0, tzinfo=dt.UTC)


def _wall(year: int, month: int, day: int, hour: int = 12) -> dt.datetime:
    """A photo's ``taken_local``: a wall clock, naive on purpose."""
    return dt.datetime.fromisoformat(f'{year:04d}-{month:02d}-{day:02d}T{hour:02d}:00:00')


async def _photos_taken(world: dict[str, Any], taken: list[dt.datetime]) -> list[int]:
    """One photo per wall clock in ``taken``, processed (both face ledger rows done) so it is eligible."""
    from _exclusion_worlds import _analyser, _refold, _sql
    from _library_gf_seed import library_photos

    pg, project = world['pg'], world['project']
    keys = await library_photos(project, len(taken))
    parser, detector, grouping = (
        _analyser(pg, 'capture_parser'),
        _analyser(pg, 'face_detector'),
        _analyser(pg, 'face_grouping'),
    )
    for key, when in zip(keys, taken, strict=True):
        _sql(
            pg,
            'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local, '
            "taken_utc, offset_minutes, has_location) VALUES (%s, %s, %s, 'ok', %s, %s, 0, false)",
            key, project, parser, when, when,
        )  # fmt: skip
    await _refold(project, keys)
    for kind, analyser in (('face_detector', detector), ('face_grouping', grouping)):
        _sql(
            pg,
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "SELECT k, %s, %s, %s, 'done' FROM unnest(%s::bigint[]) AS t(k)",
            project, kind, analyser, keys,
        )  # fmt: skip
    return keys


def _series(
    world: dict[str, Any],
    source_key: int,
    uid: str,
    years: list[int],
    *,
    days: int = 3,
    event_type: str = 'default',
    visibility: str = 'default',
    summary: str = 'Family reunion',
    person: int | None = None,
) -> None:
    from _exclusion_worlds import _sql

    for year in years:
        start = dt.date(year, 8, 10)
        _sql(
            world['pg'],
            'INSERT INTO calendar_events (project_id, source_key, external_id, recurring_event_id, summary, '
            'start_date, end_date, time_zone, event_type, status, visibility, person_entity_key, updated_at) '
            "VALUES (%s, %s, %s, %s, %s, %s, %s, 'UTC', %s, 'confirmed', %s, %s, now())",
            world['project'], source_key, f'{uid}@{year}', uid, summary, start,
            start + dt.timedelta(days=days), event_type, visibility, person,
        )  # fmt: skip


async def _make_traditions(world: dict[str, Any]) -> builder.KindResult:
    from _memories_world import bound

    from src.services.library.memories.candidates import PRODUCERS

    async with bound(world):
        return await builder.build_kind(
            world['project'],
            'tradition',
            dict(PRODUCERS)['tradition'],
            loaded=None,
            now=NOW,
            cancelled=lambda: False,
        )


def _memories(world: dict[str, Any]) -> list[tuple[int, str, str]]:
    from _exclusion_worlds import _sql

    return [
        (int(k), str(t), str(s))
        for k, t, s in _sql(
            world['pg'],
            'SELECT d.entity_key, es.name, d.title_source FROM memory_details d '
            'JOIN entity_state es ON es.entity_key = d.entity_key '
            "WHERE d.project_id = %s AND d.kind = 'tradition'",
            world['project'],
        )
    ]


def _members_by_year(world: dict[str, Any], entity: int) -> dict[int, int]:
    from _exclusion_worlds import _sql

    return {
        int(y): int(n)
        for y, n in _sql(
            world['pg'],
            "SELECT date_part('year', s.taken_local)::int, count(*) FROM membership_state m "
            'JOIN photo_state s ON s.photo_key = m.subject_key WHERE m.entity_key = %s '
            'GROUP BY 1',
            entity,
        )
    }


async def _reunion_world(world: dict[str, Any], years: list[int]) -> None:
    taken = [_wall(y, 8, 10 + i % 3, 10 + i) for y in years for i in range(9)]
    await _photos_taken(world, taken)


@pytest.fixture
def _tradition_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    from _memories_world import meanings_off

    meanings_off(monkeypatch)


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_tradition_rules')
async def test_a_yearly_series_with_photos_in_three_years_is_one_memory_with_every_year_in_it(
    world: dict[str, Any],
) -> None:
    from _calendar_album_world import source

    await _reunion_world(world, [2022, 2023, 2024])
    _series(world, source(world), 'reunion', [2022, 2023, 2024])
    made = await _make_traditions(world)
    assert (made.candidates, made.created) == (1, 1)
    ((entity, title, how),) = _memories(world)
    assert (title, how) == ('Family reunion', 'calendar')
    by_year = _members_by_year(world, entity)
    assert set(by_year) == {2022, 2023, 2024}
    assert all(n >= 1 for n in by_year.values())


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_tradition_rules')
async def test_two_years_a_disabled_calendar_and_a_person_s_series_make_none(
    world: dict[str, Any],
) -> None:
    from _calendar_album_world import source
    from _exclusion_worlds import _sql

    await _reunion_world(world, [2021, 2022, 2023, 2024])
    _series(world, source(world), 'two-years', [2023, 2024])
    _series(world, source(world, enabled=False, title='Off'), 'disabled', [2022, 2023, 2024])
    ((person,),) = _sql(
        world['pg'],
        "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'person' LIMIT 1",
        world['project'],
    )
    _series(
        world, source(world, title='Birthdays'), 'linked', [2022, 2023, 2024],
        event_type='birthday', days=1, person=person,
    )  # fmt: skip
    _series(
        world, source(world, title='Waiting'), 'waiting', [2022, 2023, 2024],
        event_type='birthday', days=1,
    )  # fmt: skip
    made = await _make_traditions(world)
    assert (made.candidates, made.created) == (0, 0)
    assert _memories(world) == []


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_tradition_rules')
async def test_a_private_series_is_titled_by_the_plain_row_and_names_nothing_of_the_entry(
    world: dict[str, Any],
) -> None:
    from _calendar_album_world import source

    await _reunion_world(world, [2022, 2023, 2024])
    _series(
        world, source(world), 'private', [2022, 2023, 2024], visibility='private', summary='Therapy'
    )
    await _make_traditions(world)
    ((_entity, title, how),) = _memories(world)
    assert (title, how) == ('Year after year', 'template')


def test_a_tradition_keeps_the_years_it_used_and_says_them_as_its_subtitle(fake: World) -> None:
    from src.domain.memory_titles import load_templates
    from src.services.library.memories.builder import _subtitle

    fake.looked[SERIES] = _years(2021, 2022, 2023, 2024)
    fake.by_year = {2021: 8, 2022: 8, 2023: 3, 2024: 8}
    (made,) = _produce()
    assert made.facts['years'] == [2021, 2022, 2024]
    assert _subtitle(made, 1, load_templates('en')) == 'Photos from 2021, 2022 and 2024'

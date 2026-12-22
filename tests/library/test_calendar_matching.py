"""Matching a calendar entry to an event: the 60 percent rule, the window of an all-day and a timed entry, the reasons,
the skipped types, and what a pass writes and deletes."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT

from src.core.exceptions import RequestRejectedError
from src.db.repos import calendar_matches as repo
from src.domain import calendar_matching as cm
from src.domain.place_names import PlaceNames
from src.services.library.calendar import matching
from tests._fake_args import fake_session, present


D = dt.date
T = dt.datetime


# --- the window ------------------------------------------------------------------------------------


def test_an_all_day_entry_is_its_local_days_with_an_exclusive_end() -> None:
    assert cm.window_of(None, None, D(2026, 6, 13), D(2026, 6, 15), 'Europe/Lisbon') == (
        T(2026, 6, 13),
        T(2026, 6, 15),
    )


@pytest.mark.parametrize('end', [None, D(2026, 6, 13), D(2026, 6, 12)])
def test_an_all_day_entry_with_no_later_end_is_one_day(end: dt.date | None) -> None:
    assert cm.window_of(None, None, D(2026, 6, 13), end, 'UTC') == (T(2026, 6, 13), T(2026, 6, 14))


def test_the_last_minute_of_an_all_day_entry_is_inside_and_midnight_after_it_is_not() -> None:
    window = cm.window_of(None, None, D(2026, 6, 13), D(2026, 6, 14), 'UTC')
    assert window is not None
    lo, hi = window
    assert lo <= T(2026, 6, 13, 23, 59, 59) < hi
    assert not lo <= T(2026, 6, 14, 0, 0) < hi


def test_a_timed_entry_is_read_as_the_wall_clock_of_its_zone() -> None:
    start = T(2026, 6, 13, 19, 0, tzinfo=dt.UTC)
    end = T(2026, 6, 13, 21, 30, tzinfo=dt.UTC)
    assert cm.window_of(start, end, None, None, 'Europe/Lisbon') == (
        T(2026, 6, 13, 20, 0),
        T(2026, 6, 13, 22, 30),
    )
    assert cm.window_of(start, end, None, None, 'America/New_York') == (
        T(2026, 6, 13, 15, 0),
        T(2026, 6, 13, 17, 30),
    )


def test_a_timed_entry_with_no_end_lasts_an_hour_and_one_with_no_start_has_no_window() -> None:
    start = T(2026, 6, 13, 19, 0, tzinfo=dt.UTC)
    assert cm.window_of(start, None, None, None, 'UTC') == (T(2026, 6, 13, 19), T(2026, 6, 13, 20))
    assert cm.window_of(start, start, None, None, 'UTC') == (T(2026, 6, 13, 19), T(2026, 6, 13, 20))
    assert cm.window_of(None, None, None, None, 'UTC') is None


# --- the 60 percent rule and the reasons -------------------------------------------------------------


@pytest.mark.parametrize(('inside', 'total'), [(3, 5), (6, 10), (60, 100), (5, 5), (84, 100)])
def test_at_least_sixty_percent_inside_matches(inside: int, total: int) -> None:
    assert cm.score_of(inside, total, None) is not None


@pytest.mark.parametrize(('inside', 'total'), [(59, 100), (2, 5), (0, 4), (1, 2), (0, 0)])
def test_less_than_sixty_percent_or_no_photo_does_not_match(inside: int, total: int) -> None:
    assert cm.score_of(inside, total, None) is None


def test_the_score_follows_the_share_and_a_place_raises_it() -> None:
    plain = cm.score_of(9, 10, None)
    placed = cm.score_of(9, 10, 'Sintra')
    assert plain is not None
    assert placed is not None
    assert placed.score > plain.score
    assert present(cm.score_of(10, 10, 'Sintra')).score == 1.0
    assert present(cm.score_of(10, 10, None)).score < 1.0
    assert present(cm.score_of(6, 10, None)).score < plain.score


def test_the_reasons_are_served_words_with_their_values() -> None:
    placed = cm.score_of(9, 10, 'Sintra')
    assert placed is not None
    assert placed.reasons == [
        {'label': 'Photos inside the entry', 'value': '90%'},
        {'label': 'Place agrees', 'value': 'Sintra'},
    ]
    assert present(cm.score_of(9, 10, None)).reasons == [
        {'label': 'Photos inside the entry', 'value': '90%'}
    ]


@pytest.mark.parametrize(
    ('text', 'label', 'expected'),
    [
        ('Quinta da Regaleira, Sintra', 'Sintra, Portugal', 'Sintra'),
        ('SÃO PEDRO, Sintra', 'Sintra, Portugal', 'Sintra'),
        ('Lisboa', 'Lisboa, Portugal', 'Lisboa'),
        ('Rua do Ouro, Lisbon, Portugal', 'Lisbon', 'Lisbon'),
        ('Sintrado', 'Sintra, Portugal', None),
        ('Home', 'Sintra, Portugal', None),
        (None, 'Sintra, Portugal', None),
        ('Sintra', None, None),
        ('PT', 'PT, Sintra', None),
        ('Zürich HB', 'Zurich, Switzerland', 'Zurich'),
    ],
)
def test_a_place_name_of_the_event_that_is_a_word_of_the_entry_text(
    text: str | None, label: str | None, expected: str | None
) -> None:
    assert cm.place_agrees(text, label) == expected


def test_the_skipped_types_are_the_ones_that_say_where_a_person_works() -> None:
    assert {'focusTime', 'outOfOffice', 'workingLocation'} == cm.SKIPPED_TYPES
    assert 'fromGmail' not in cm.SKIPPED_TYPES


# --- a pass: what is written and what is deleted ------------------------------------------------------


class World:
    def __init__(self) -> None:
        self.entries: list[repo.EntryWindow] = []
        self.spans: dict[int, tuple[dt.datetime, dt.datetime, str | None]] = {}
        self.candidates: list[repo.Candidate] = []
        self.entry_candidates: list[int] = []
        self.shares: list[repo.Share] = []
        self.written: list[repo.Suggestion] = []
        self.dropped: list[dict[str, Any]] = []
        self.asked_pairs: list[Any] = []
        self.states: dict[uuid.UUID, str] = {}
        self.known: set[uuid.UUID] = set()
        self.people: dict[int, str] = {}
        self.on_photos: set[tuple[int, int]] = set()
        self.excluded_asked: list[list[int]] = []
        self.people_asked: list[list[tuple[int, int, dt.datetime, dt.datetime, int]]] = []

    async def entries_of(self, session: Any, project: Any, keys: Any) -> list[repo.EntryWindow]:
        return [e for e in self.entries if e.calendar_event_key in keys]

    async def candidate_events(self, session: Any, project: Any, windows: Any) -> list[Any]:
        return [c for c in self.candidates if c.key in windows]

    async def event_spans(self, session: Any, project: Any, keys: Any) -> Any:
        return {k: v for k, v in self.spans.items() if k in keys}

    async def candidate_entries(self, session: Any, project: Any, spans: Any) -> list[int]:
        return self.entry_candidates

    async def shares_of(
        self, session: Any, pairs: Any, where: Any, params: Any
    ) -> list[repo.Share]:
        self.asked_pairs.append((list(pairs), list(where)))
        return self.shares

    async def named_people(self, session: Any, project: Any, exclude: Any) -> dict[int, str]:
        self.excluded_asked.append(list(exclude))
        return {k: v for k, v in self.people.items() if k not in exclude}

    async def people_present(
        self, session: Any, rows: Any, where: Any, params: Any
    ) -> set[tuple[int, int, int]]:
        self.people_asked.append(list(rows))
        return {(k, ev, p) for k, ev, _lo, _hi, p in rows if (ev, p) in self.on_photos}

    async def auto_accept(self, session: Any, project: Any, keys: Any) -> int:
        return 0

    async def album_limits(self, session: Any, project: Any, keys: Any) -> dict[int, int | None]:
        return {}

    async def upsert_suggestions(self, session: Any, project: Any, rows: Any) -> int:
        self.written.extend(rows)
        return len(rows)

    async def drop_stale(self, session: Any, project: Any, **kw: Any) -> int:
        self.dropped.append(kw)
        return 0

    async def match_by_id(self, session: Any, project: Any, match_id: uuid.UUID) -> Any:
        return SimpleNamespace(event_entity_key=1) if match_id in self.known else None

    async def lock_event(self, session: Any, event_entity_key: int) -> bool:
        return True

    async def set_state(self, session: Any, project: Any, match_id: uuid.UUID, state: str) -> bool:
        self.states[match_id] = state
        return True


def _entry(key: int, **over: Any) -> repo.EntryWindow:
    base: dict[str, Any] = {
        'calendar_event_key': key,
        'start_at': None,
        'end_at': None,
        'start_date': D(2026, 6, 13),
        'end_date': D(2026, 6, 14),
        'time_zone': 'UTC',
        'location_text': None,
    }
    return repo.EntryWindow(**{**base, **over})


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    made = World()

    async def scope_for(session: Any, project: Any, f: Any) -> Any:
        return object()

    for name in (
        'entries_of',
        'candidate_events',
        'event_spans',
        'candidate_entries',
        'named_people',
        'people_present',
        'auto_accept',
        'album_limits',
        'upsert_suggestions',
        'drop_stale',
        'match_by_id',
        'lock_event',
        'set_state',
    ):
        monkeypatch.setattr(repo, name, getattr(made, name))
    monkeypatch.setattr(repo, 'shares', made.shares_of)
    monkeypatch.setattr(matching, 'timeline', SimpleNamespace(scope_for=scope_for))
    monkeypatch.setattr(
        matching,
        'query',
        SimpleNamespace(
            build=lambda scope, spec: SimpleNamespace(where=['s.visible'], params={}),
            ListSpec=lambda f: f,
        ),
    )
    monkeypatch.setattr(matching, 'project_tx', lambda s, p: _Tx())

    async def names(*_a: Any) -> PlaceNames:
        return PlaceNames(places=True, towns=True, event_labels=True)

    monkeypatch.setattr(matching.event_places, 'names_now', names)

    async def nothing(*a: Any, **k: Any) -> Any:
        return 0

    monkeypatch.setattr(
        matching,
        'albums',
        SimpleNamespace(suggest_calendar_albums=nothing, pin_matches=nothing),
    )
    return made


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


def test_an_entry_with_enough_photos_inside_is_suggested_with_its_reasons(world: World) -> None:
    world.entries = [_entry(1, location_text='Sintra')]
    world.candidates = [repo.Candidate(1, 70, 'Sintra, Portugal'), repo.Candidate(1, 71, None)]
    world.shares = [repo.Share(1, 70, 9, 10), repo.Share(1, 71, 5, 10)]
    written = asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    assert written == 1
    (row,) = world.written
    assert (row.calendar_event_key, row.event_entity_key) == (1, 70)
    assert [r['label'] for r in row.reasons] == ['Photos inside the entry', 'Place agrees']
    (drop,) = world.dropped
    assert drop['entry_keys'] == [1]
    assert drop['kept'] == [(1, 70)]


def test_a_label_that_may_not_be_named_makes_no_place_reason(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def coarse_and_not_cut(*_a: Any) -> PlaceNames:
        return PlaceNames(places=True)

    monkeypatch.setattr(matching.event_places, 'names_now', coarse_and_not_cut)
    world.entries = [_entry(1, location_text='Sintra')]
    world.candidates = [repo.Candidate(1, 70, 'Sintra, Portugal')]
    world.shares = [repo.Share(1, 70, 9, 10)]
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    (row,) = world.written
    assert [r['label'] for r in row.reasons] == ['Photos inside the entry']


def test_the_photos_are_counted_through_the_library_filter_and_the_entry_window(
    world: World,
) -> None:
    world.entries = [_entry(1)]
    world.candidates = [repo.Candidate(1, 70, None)]
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    ((pairs, where),) = world.asked_pairs
    assert pairs == [(1, 70, T(2026, 6, 13), T(2026, 6, 14))]
    assert where == ['s.visible']


def test_an_entry_that_no_longer_matches_has_its_suggestions_dropped(world: World) -> None:
    world.entries = [_entry(1), _entry(2)]
    world.candidates = [repo.Candidate(1, 70, None)]
    world.shares = [repo.Share(1, 70, 1, 10)]
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1, 2, 3]))
    assert world.written == []
    (drop,) = world.dropped
    assert drop['entry_keys'] == [1, 2, 3]
    assert drop['kept'] == []


def test_an_entry_with_no_start_or_no_candidate_event_writes_nothing(world: World) -> None:
    world.entries = [_entry(1, start_date=None, end_date=None)]
    world.candidates = [repo.Candidate(1, 70, None)]
    assert asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1])) == 0
    assert world.written == []


def test_a_pass_works_in_bounded_chunks(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(matching, 'CHUNK', 2)
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1, 2, 3, 4, 5]))
    assert [d['entry_keys'] for d in world.dropped] == [[1, 2], [3, 4], [5]]


def test_a_built_event_is_matched_to_the_entries_that_overlap_it(world: World) -> None:
    world.spans = {70: (T(2026, 6, 13, 10), T(2026, 6, 13, 18), 'Sintra, Portugal')}
    world.entry_candidates = [1, 2]
    world.entries = [
        _entry(1, location_text='Sintra'),
        _entry(2, start_date=D(2026, 6, 20), end_date=D(2026, 6, 21)),
    ]
    world.shares = [repo.Share(1, 70, 10, 10)]
    asyncio.run(matching.match_events(NO_SESSION, PROJECT, [70]))
    ((pairs, _),) = world.asked_pairs
    assert pairs == [(1, 70, T(2026, 6, 13), T(2026, 6, 14))]
    (row,) = world.written
    assert (row.calendar_event_key, row.event_entity_key) == (1, 70)
    assert world.dropped[0]['event_keys'] == [70]


def test_a_deleted_event_has_its_suggestions_dropped(world: World) -> None:
    asyncio.run(matching.match_events(NO_SESSION, PROJECT, [70]))
    assert world.written == []
    assert world.dropped[0]['event_keys'] == [70]
    assert world.dropped[0]['kept'] == []


# --- a person named in the title ------------------------------------------------------------------------


def _named_world(world: World, **entry: Any) -> None:
    world.entries = [_entry(1, summary='Visit Grandma Rosa', **entry)]
    world.candidates = [repo.Candidate(1, 70, None)]
    world.shares = [repo.Share(1, 70, 10, 10)]
    world.people = {5: 'Rosa', 6: 'Grandma Rosa', 7: 'Anna'}


def _labels(world: World) -> list[str]:
    (row,) = world.written
    return [r['label'] for r in row.reasons]


def test_a_person_named_in_the_title_who_is_on_a_photo_inside_the_window_raises_the_match(
    world: World,
) -> None:
    _named_world(world)
    world.on_photos = {(70, 5)}
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    (row,) = world.written
    assert _labels(world) == ['Photos inside the entry', 'Named in the title']
    assert row.score == pytest.approx(0.95)
    assert row.reasons[-1]['value'] == '1 of 2 named in the title are in the photos'


def test_a_named_person_who_is_on_no_photo_inside_the_window_adds_no_reason(world: World) -> None:
    _named_world(world)
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    assert _labels(world) == ['Photos inside the entry']
    (row,) = world.written
    assert row.score == pytest.approx(0.85)


def test_a_private_entry_never_gets_the_people_reason(world: World) -> None:
    for visibility in ('private', 'confidential'):
        world.written.clear()
        world.people_asked.clear()
        _named_world(world, visibility=visibility)
        world.on_photos = {(70, 5)}
        asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
        assert _labels(world) == ['Photos inside the entry']
        assert world.people_asked in ([], [[]])


def test_a_person_under_an_exclusion_rule_is_never_named(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.domain.library_visibility import ActiveRule

    _named_world(world)
    world.on_photos = {(70, 5), (70, 6)}
    rule = ActiveRule(1, 'person', 'block', {}, person_key=5)
    monkeypatch.setattr(matching, 'rules_of', lambda scope: (rule,))
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    assert world.excluded_asked == [[5]]
    asked = {person for _k, _ev, _lo, _hi, person in world.people_asked[0]}
    assert asked == {6}


def test_the_reason_and_the_row_hold_no_name_or_key(world: World) -> None:
    _named_world(world)
    world.on_photos = {(70, 5), (70, 6)}
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    (row,) = world.written
    stored = repr(row.reasons)
    assert 'Rosa' not in stored
    assert 'Grandma' not in stored
    assert row.reasons[-1]['value'] == '2 of 2 named in the title are in the photos'


def test_the_people_are_asked_once_for_the_pairs_that_scored(world: World) -> None:
    _named_world(world)
    world.candidates = [repo.Candidate(1, 70, None), repo.Candidate(1, 71, None)]
    world.shares = [repo.Share(1, 70, 10, 10), repo.Share(1, 71, 2, 10)]
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    assert len(world.people_asked) == 1
    assert {ev for _k, ev, *_ in world.people_asked[0]} == {70}


def test_an_entry_that_names_nobody_asks_nothing(world: World) -> None:
    _named_world(world)
    world.entries = [_entry(1, summary='Dentist')]
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    assert world.people_asked in ([], [[]])
    assert _labels(world) == ['Photos inside the entry']


# --- the decision ---------------------------------------------------------------------------------------


def test_a_decision_sets_the_state_and_an_unknown_match_is_404(world: World) -> None:
    mine = uuid.uuid4()
    world.known.add(mine)
    assert (
        asyncio.run(matching.decide(NO_SESSION, PROJECT, str(mine), 'accepted')).state == 'accepted'
    )
    asyncio.run(matching.decide(NO_SESSION, PROJECT, str(mine), 'rejected'))
    assert world.states[mine] == 'rejected'
    for wanted in (str(uuid.uuid4()), 'not-a-uuid'):
        with pytest.raises(RequestRejectedError) as raised:
            asyncio.run(matching.decide(NO_SESSION, PROJECT, wanted, 'accepted'))
        assert raised.value.status_code == 404


@pytest.mark.parametrize('gone', ['lock_event', 'set_state'])
def test_a_decision_on_an_event_or_a_match_that_is_gone_is_404(
    world: World, monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    mine = uuid.uuid4()
    world.known.add(mine)

    async def missing(*args: Any, **kw: Any) -> bool:
        return False

    monkeypatch.setattr(repo, gone, missing)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(matching.decide(NO_SESSION, PROJECT, str(mine), 'accepted'))
    assert raised.value.status_code == 404


# --- who decided -----------------------------------------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(self, statement: Any, *args: Any, **kw: Any) -> Any:
        self.statements.append(statement)
        return SimpleNamespace(rowcount=1)


def test_a_decision_records_that_the_person_made_it_and_when() -> None:
    from sqlalchemy.dialects import postgresql

    recorder = _Recorder()
    asyncio.run(repo.set_state(fake_session(recorder), PROJECT, uuid.uuid4(), 'accepted'))
    (statement,) = recorder.statements
    compiled = statement.compile(dialect=postgresql.dialect())
    assert compiled.params['decided_by'] == 'person'
    assert 'decided_at=now()' in str(compiled).replace(' ', '')
    assert compiled.params['state'] == 'accepted'


def test_the_list_serves_who_decided_each_match(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.schemas.curation.library_calendar import CalendarEventRow, CalendarMatchesQuery
    from src.schemas.curation.library_create import EventCard
    from src.schemas.curation.library_organise import sample

    ids = [uuid.uuid4(), uuid.uuid4()]
    page = [
        repo.MatchRow(ids[0], 'accepted', 0.9, [], 1, 70, 'person'),
        repo.MatchRow(ids[1], 'accepted', 0.9, [], 2, 70, None),
    ]

    async def matches_page(*a: Any, **k: Any) -> list[repo.MatchRow]:
        return page

    async def entries_by_keys(session: Any, project: Any, keys: Any) -> dict[int, Any]:
        return {k: k for k in keys}

    async def cards_of(session: Any, project: Any, keys: Any) -> dict[int, Any]:
        return {k: EventCard.model_validate(sample(EventCard)) for k in keys}

    async def total(*a: Any, **k: Any) -> int:
        return 2

    monkeypatch.setattr(repo, 'matches_page', matches_page)
    monkeypatch.setattr(repo, 'matches_total', total)
    monkeypatch.setattr(matching.calendar_repo, 'entries_by_keys', entries_by_keys)
    monkeypatch.setattr(matching.event_lists, 'cards_of', cards_of)
    monkeypatch.setattr(
        matching, 'entry_row', lambda e: CalendarEventRow.model_validate(sample(CalendarEventRow))
    )
    served = asyncio.run(
        matching.list_matches(NO_SESSION, PROJECT, CalendarMatchesQuery(state='accepted'))
    )
    assert [m.decided_by for m in served.matches] == ['person', None]


def test_the_entry_bounds_are_the_windows_the_statement_compared_with() -> None:
    """``(lo AT TIME ZONE 'UTC') - make_interval(days => span, hours => slack)``, the same for ``hi`` plus
    the slack, ``(lo - span days)::date`` and ``hi::date``; an aware time is read in UTC first."""
    lo = dt.datetime.fromisoformat('2022-06-13T10:00:00')
    hi = dt.datetime.fromisoformat('2022-06-14T02:00:00')
    aware = (dt.datetime(2022, 6, 13, 12, tzinfo=dt.timezone(dt.timedelta(hours=2))), hi)
    bounds = repo.entry_bounds([(lo, hi), aware])
    span, slack = repo.MAX_EVENT_DAYS, repo.SLACK_HOURS
    assert bounds['at_los'][0] == lo.replace(tzinfo=dt.UTC) - dt.timedelta(days=span, hours=slack)
    assert bounds['at_his'][0] == hi.replace(tzinfo=dt.UTC) + dt.timedelta(hours=slack)
    assert bounds['day_los'][0] == (lo - dt.timedelta(days=span)).date()
    assert bounds['day_his'][0] == dt.date(2022, 6, 14)
    assert bounds['at_los'][1] == bounds['at_los'][0], 'noon at UTC+2 is 10:00 UTC'

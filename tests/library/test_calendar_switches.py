"""The two switches of a calendar: the album suggestion limit and the automatic accept limit.

Both are off until the person turns them on. The machine accepts only a match that is still ``suggested``, and the
albums are asked for at both matching tails, so an entry synced before its photos arrive gets its suggestion when
the events job runs, with no new sync.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT
from _calendar_sources_fake import SourcesRepo, Tx
from pydantic import ValidationError

from src.db.repos import calendar_matches as repo
from src.domain.place_names import PlaceNames
from src.schemas.curation.library_calendar import CalendarSourcesPatch
from src.services.library.calendar import matching, sources


class Calls:
    """What the two matching tails ask of the album functions and of the automatic accept."""

    def __init__(self) -> None:
        self.suggest: list[tuple[list[int], dict[int, int | None]]] = []
        self.pinned: list[list[int]] = []
        self.accepted_for: list[list[int]] = []
        self.limits: dict[int, int | None] = {}


def _entry(key: int) -> repo.EntryWindow:
    return repo.EntryWindow(
        key, None, None, dt.date(2026, 6, 13), dt.date(2026, 6, 14), 'UTC', None
    )


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    made = Calls()

    async def scope_for(session: Any, project: Any, f: Any) -> Any:
        return object()

    async def entries_of(session: Any, project: Any, keys: Any) -> list[repo.EntryWindow]:
        return [_entry(k) for k in keys]

    async def candidate_entries(session: Any, project: Any, spans: Any) -> list[int]:
        return [1, 2]

    async def event_spans(session: Any, project: Any, keys: Any) -> Any:
        start = dt.datetime.fromisoformat('2026-06-13T10:00:00')
        return {70: (start, start + dt.timedelta(hours=8), None)}

    async def candidate_events(session: Any, project: Any, windows: Any) -> list[Any]:
        return [repo.Candidate(k, 70, None) for k in windows]

    async def shares(session: Any, pairs: Any, where: Any, params: Any) -> list[repo.Share]:
        return [repo.Share(p[0], p[1], 10, 10) for p in pairs]

    async def nothing(*a: Any, **k: Any) -> int:
        return 0

    async def accept(session: Any, project: Any, keys: Any) -> int:
        made.accepted_for.append(list(keys))
        return 0

    async def album_limits(session: Any, project: Any, keys: Any) -> dict[int, int | None]:
        return dict(made.limits)

    async def suggest(session: Any, project: Any, keys: Any, *, auto_min_photos: Any) -> list[int]:
        made.suggest.append((list(keys), dict(auto_min_photos)))
        return []

    async def pin(session: Any, project: Any, keys: Any) -> int:
        made.pinned.append(list(keys))
        return 0

    for name, fake in {
        'entries_of': entries_of,
        'candidate_entries': candidate_entries,
        'event_spans': event_spans,
        'candidate_events': candidate_events,
        'shares': shares,
        'upsert_suggestions': nothing,
        'drop_stale': nothing,
        'auto_accept': accept,
        'album_limits': album_limits,
    }.items():
        monkeypatch.setattr(repo, name, fake)
    monkeypatch.setattr(matching, 'timeline', SimpleNamespace(scope_for=scope_for))
    monkeypatch.setattr(
        matching,
        'query',
        SimpleNamespace(
            build=lambda scope, spec: SimpleNamespace(where=['s.visible'], params={}),
            ListSpec=lambda f: f,
        ),
    )
    monkeypatch.setattr(matching, 'project_tx', lambda s, p: Tx())

    async def names(*_a: Any) -> PlaceNames:
        return PlaceNames(places=True, towns=True, event_labels=True)

    monkeypatch.setattr(matching.event_places, 'names_now', names)
    monkeypatch.setattr(
        matching,
        'albums',
        SimpleNamespace(suggest_calendar_albums=suggest, pin_matches=pin),
    )
    return made


def test_a_sync_asks_for_the_albums_of_its_entries_and_pins_them(calls: Calls) -> None:
    calls.limits = {5: None}
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1, 2]))
    assert calls.suggest == [([1, 2], {5: None})]
    assert calls.pinned == [[1, 2]]


def test_both_switches_off_ask_for_the_albums_with_no_limit(calls: Calls) -> None:
    calls.limits = {5: None, 6: None}
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1]))
    ((_, limits),) = calls.suggest
    assert set(limits.values()) == {None}


def test_an_entry_synced_before_its_photos_gets_its_album_when_the_events_job_runs(
    calls: Calls,
) -> None:
    """No sync runs here: the events job alone asks for the album of the entries its events overlap."""
    calls.limits = {5: 20}
    asyncio.run(matching.match_events(NO_SESSION, PROJECT, [70]))
    assert calls.suggest == [([1, 2], {5: 20})]
    assert calls.pinned == [[1, 2]]


def test_an_events_run_with_no_overlapping_entry_asks_for_nothing(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(*a: Any, **k: Any) -> list[int]:
        return []

    monkeypatch.setattr(repo, 'candidate_entries', none)
    asyncio.run(matching.match_events(NO_SESSION, PROJECT, [70]))
    assert calls.suggest == []
    assert calls.pinned == []


def test_a_large_run_asks_once_for_all_its_entries(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(matching, 'CHUNK', 2)
    asyncio.run(matching.match_entries(NO_SESSION, PROJECT, [1, 2, 3, 4, 5]))
    assert calls.accepted_for == [[1, 2], [3, 4], [5]]
    assert calls.suggest == [([1, 2, 3, 4, 5], {})]


# --- the patch ---------------------------------------------------------------------------------------------


@pytest.fixture
def patch_world(monkeypatch: pytest.MonkeyPatch) -> SourcesRepo:
    made = SourcesRepo()

    async def no_counts(*a: Any, **k: Any) -> dict[int, tuple[int, int]]:
        return {}

    monkeypatch.setattr(repo, 'trust_counts', no_counts)
    monkeypatch.setattr(sources, 'repo', made)
    monkeypatch.setattr(sources, 'project_tx', lambda s, p: Tx())
    return made


def _patch(world: SourcesRepo, *rows: dict[str, Any]) -> Any:
    body = CalendarSourcesPatch.model_validate({'sources': list(rows)})
    return asyncio.run(
        sources.patch_sources(NO_SESSION, PROJECT, str(world.account.account_id), body)
    )


def test_the_list_serves_both_switches(patch_world: SourcesRepo) -> None:
    served = asyncio.run(
        sources.list_sources(NO_SESSION, PROJECT, str(patch_world.account.account_id))
    )
    assert [(s.auto_album_min_photos, s.auto_accept_min_score) for s in served.sources] == [
        (20, pytest.approx(0.9)),
        (None, None),
    ]


def test_a_switch_left_out_is_unchanged_and_an_explicit_null_turns_it_off(
    patch_world: SourcesRepo,
) -> None:
    first, second = list(patch_world.rows)
    done = _patch(
        patch_world,
        {'source_id': str(first), 'enabled': True, 'auto_accept_min_score': None},
        {'source_id': str(second), 'enabled': True, 'auto_album_min_photos': 8},
    )
    assert patch_world.rows[first] == {
        'enabled': True,
        'album': 20,
        'accept': None,
        'dismissed': None,
    }
    assert patch_world.rows[second] == {
        'enabled': True,
        'album': 8,
        'accept': None,
        'dismissed': None,
    }
    assert [(s.auto_album_min_photos, s.auto_accept_min_score) for s in done.sources] == [
        (20, None),
        (8, None),
    ]


def test_a_toggle_that_names_no_switch_writes_no_limit(patch_world: SourcesRepo) -> None:
    first, second = list(patch_world.rows)
    _patch(
        patch_world,
        {'source_id': str(first), 'enabled': False},
        {'source_id': str(second), 'enabled': False},
    )
    assert patch_world.writes == [([first, second], False, {})]


@pytest.mark.parametrize(
    'bad',
    [
        {'auto_album_min_photos': 0},
        {'auto_accept_min_score': 0.4},
        {'auto_accept_min_score': 1.1},
    ],
)
def test_a_value_out_of_range_is_refused_before_anything_is_written(
    patch_world: SourcesRepo, bad: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        CalendarSourcesPatch.model_validate(
            {'sources': [{'source_id': str(uuid.uuid4()), 'enabled': True, **bad}]}
        )
    assert patch_world.writes == []


# --- the automatic accept against PostgreSQL (pending the wave run) --------------------------------------


@pytest.fixture
def seeded(pg: Any) -> Any:
    from _calendar_matches_seed import Matches
    from db._library_people_seed import new_people_world

    return Matches(new_people_world(pg))


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_with_both_switches_off_no_match_is_decided_by_the_machine(seeded: Any) -> None:
    source = seeded.source()
    entries = [seeded.match(source, score=s) for s in (0.6, 0.9, 1.0)]
    accepted = seeded.w.run(lambda s: repo.auto_accept(s, seeded.w.project, entries))
    assert accepted == 0
    assert set(seeded.states(*entries).values()) == {('suggested', None)}


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_only_suggested_matches_at_or_above_the_limit_are_accepted_and_a_rejected_one_stays(
    seeded: Any,
) -> None:
    source = seeded.source(auto_accept_min_score=0.8)
    other = seeded.source()
    low = seeded.match(source, score=0.7)
    at = seeded.match(source, score=0.8)
    high = seeded.match(source, score=0.95)
    rejected = seeded.match(source, score=0.99, state='rejected', decided_by='person')
    kept = seeded.match(source, score=0.99, state='accepted', decided_by='person')
    elsewhere = seeded.match(other, score=0.99)
    keys = [low, at, high, rejected, kept, elsewhere]
    accepted = seeded.w.run(lambda s: repo.auto_accept(s, seeded.w.project, keys))
    assert accepted == 2
    assert seeded.states(*keys) == {
        low: ('suggested', None),
        at: ('accepted', 'auto'),
        high: ('accepted', 'auto'),
        rejected: ('rejected', 'person'),
        kept: ('accepted', 'person'),
        elsewhere: ('suggested', None),
    }


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_calendar_that_is_switched_off_accepts_nothing_and_only_the_asked_entries_are_read(
    seeded: Any,
) -> None:
    off = seeded.source(auto_accept_min_score=0.6, enabled=False)
    on = seeded.source(auto_accept_min_score=0.6)
    in_off = seeded.match(off, score=0.9)
    asked = seeded.match(on, score=0.9)
    not_asked = seeded.match(on, score=0.9)
    seeded.w.run(lambda s: repo.auto_accept(s, seeded.w.project, [in_off, asked]))
    assert seeded.states(in_off, asked, not_asked) == {
        in_off: ('suggested', None),
        asked: ('accepted', 'auto'),
        not_asked: ('suggested', None),
    }


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_ref_of_an_event_names_the_entry_it_is_matched_with(seeded: Any) -> None:
    entry = seeded.match(seeded.source(), score=0.9, state='accepted')
    event_key, entry_id = seeded.w.sql(
        'SELECT m.event_entity_key, c.calendar_event_id FROM calendar_matches m '
        'JOIN calendar_events c USING (calendar_event_key) WHERE c.calendar_event_key = %s',
        entry,
    )[0]
    got = seeded.w.run(lambda s: repo.refs_of(s, [event_key]))
    assert got[event_key].calendar_event_id == entry_id


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_album_limits_are_those_of_the_calendars_of_the_entries(seeded: Any) -> None:
    a = seeded.source(auto_album_min_photos=20)
    b = seeded.source()
    entries = [seeded.match(a, score=0.9), seeded.match(a, score=0.9), seeded.match(b, score=0.9)]
    got = seeded.w.run(lambda s: repo.album_limits(s, seeded.w.project, entries))
    assert got == {a: 20, b: None}


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_dismissed_offer_is_stored_beside_the_limits_and_a_column_not_named_stays(
    seeded: Any,
) -> None:
    from src.db.repos import library_calendar as calendars

    a = seeded.source(auto_album_min_photos=20)
    source_id = seeded.w.sql('SELECT source_id FROM calendar_sources WHERE source_key = %s', a)[0][
        0
    ]
    seeded.w.run(
        lambda s: calendars.set_enabled(
            s,
            seeded.w.project,
            seeded.account,
            [source_id],
            True,
            limits={'trust_offer_dismissed': 'disable'},
        )
    )
    row = seeded.w.sql(
        'SELECT trust_offer_dismissed, auto_album_min_photos FROM calendar_sources WHERE source_key = %s',
        a,
    )[0]
    assert tuple(row) == ('disable', 20)

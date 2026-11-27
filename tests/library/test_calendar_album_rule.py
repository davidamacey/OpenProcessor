"""The rule of an album of a calendar entry: ``during`` compiles to ranges of the capture time, only a
``calendar_album`` may hold it, and the scope reads the windows of the entries once per request."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import calendar, compile_rule
from src.db.queries.library_filter.objects import CalendarAlbumScope, LibraryScope
from src.db.repos.calendar_albums import EntryTimes
from src.domain.library_rules import RuleError
from src.schemas.curation.library_rules import LibraryRule
from src.services.library import query, smart_albums


ENTRY = str(uuid.uuid4())
OTHER = str(uuid.uuid4())


def wall(year: int, month: int, day: int, hour: int = 0) -> dt.datetime:
    """A wall clock: the naive time a photo's ``taken_local`` holds."""
    return dt.datetime(year, month, day, hour, tzinfo=dt.UTC).replace(tzinfo=None)


LO = wall(2026, 6, 13, 15)
HI = wall(2026, 6, 14, 1)


def _scope(**windows: tuple[dt.datetime, dt.datetime]) -> LibraryScope:
    return LibraryScope(
        project_id=PROJECT,
        location_policy='store',
        calendar_albums={'album': CalendarAlbumScope(7, windows, meanings_on=False)},
    )


def _during(value: Any, scope: LibraryScope) -> tuple[str, dict[str, Any]]:
    b = Binder()
    return calendar.condition('calendar_event', 'during', value, scope, b), dict(b.params)


def _rule(op: str) -> LibraryRule:
    cond = {'field': 'calendar_event', 'op': op, 'value': [ENTRY]}
    return LibraryRule.model_validate({'match': 'all', 'rules': [cond]})


def test_during_is_a_range_on_the_capture_time_closed_at_lo_and_open_at_hi() -> None:
    sql, params = _during([ENTRY], _scope(**{ENTRY: (LO, HI)}))
    assert 's.taken_local >=' in sql
    assert 's.taken_local <' in sql
    assert '<=' not in sql
    assert 'calendar_matches' not in sql
    assert list(params.values()) == [LO, HI]


def test_several_entries_are_ored_ranges() -> None:
    other = (LO + dt.timedelta(days=9), HI + dt.timedelta(days=9))
    sql, params = _during([ENTRY, OTHER], _scope(**{ENTRY: (LO, HI), OTHER: other}))
    assert sql.count(' OR ') == 1
    assert len(params) == 4


def test_an_entry_that_no_longer_exists_keeps_no_photo() -> None:
    sql, params = _during([ENTRY], _scope())
    assert sql == 'FALSE'
    assert params == {}


def test_a_scope_that_carries_no_windows_keeps_nothing() -> None:
    plain = LibraryScope(project_id=PROJECT, location_policy='store')
    assert _during([ENTRY], plain)[0] == 'FALSE'


@pytest.mark.parametrize('value', [['not-a-uuid'], []])
def test_during_refuses_a_value_that_is_not_entry_ids(value: Any) -> None:
    with pytest.raises(ValueError, match='calendar_event'):
        _during(value, _scope())


def test_in_and_summary_contains_compile_as_before() -> None:
    scope = _scope()
    b = Binder()
    sql = calendar.condition('calendar_event', 'in', [ENTRY], scope, b)
    assert "cm.state = 'accepted'" in sql
    assert 'taken_local' not in sql
    sql = calendar.condition('calendar_event', 'summary_contains', ['trip'], scope, Binder())
    assert 'position(' in sql


def test_a_rule_with_during_compiles_through_the_registry() -> None:
    rule = _rule('during').model_dump(mode='json')
    sql = compile_rule(rule, _scope(**{ENTRY: (LO, HI)}), Binder())
    assert 's.taken_local >=' in sql


def test_the_served_schema_does_not_offer_during() -> None:
    assert 'during' not in calendar.RULE_FIELDS[1].operators
    assert 'during' in calendar.ALBUM_EVENT_FIELD.operators


def test_a_calendar_album_may_hold_during() -> None:
    plain = smart_albums.check_rule(_rule('during'), 'calendar_album')
    assert plain['rules'][0]['op'] == 'during'


@pytest.mark.parametrize('kind', ['smart_album', 'saved_search'])
def test_a_smart_album_or_saved_search_refuses_during_with_the_served_sentence(kind: str) -> None:
    with pytest.raises(RuleError, match=r"unknown operator 'during' for calendar_event"):
        smart_albums.check_rule(_rule('during'), kind)


@pytest.mark.parametrize('op', ['in', 'summary_contains'])
@pytest.mark.parametrize('kind', ['smart_album', 'saved_search', 'calendar_album'])
def test_the_other_two_operators_stay_valid_for_every_kind(kind: str, op: str) -> None:
    assert smart_albums.check_rule(_rule(op), kind)['rules'][0]['op'] == op


# --- the scope reads the windows of the entries the rule follows, once ---------------------------------


class _Fixture:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.asked: list[list[uuid.UUID]] = []
        self.entries: list[EntryTimes] = []
        self.meanings = 0
        monkeypatch.setattr(query.calendar_albums_repo, 'entry_times', self._entry_times)
        monkeypatch.setattr(query.meanings_document, 'load_set', self._load)
        monkeypatch.setattr(query.meanings_status, 'current', self._current)

    async def _entry_times(self, session: Any, project: Any, ids: Any) -> list[EntryTimes]:
        self.asked.append(list(ids))
        return [e for e in self.entries if e.calendar_event_id in ids]

    async def _load(self) -> None:
        return None

    async def _current(self, session: Any, project: Any, loaded: Any) -> Any:
        self.meanings += 1
        return SimpleNamespace(on=True)


def _timed(entry: str) -> EntryTimes:
    start = dt.datetime(2026, 6, 13, 16, tzinfo=dt.UTC)
    return EntryTimes(uuid.UUID(entry), start, start + dt.timedelta(hours=4), None, None, 'UTC')


def test_the_scope_turns_each_entry_into_its_window_in_one_read(monkeypatch) -> None:
    fixture = _Fixture(monkeypatch)
    fixture.entries = [_timed(ENTRY)]
    rule = _rule('during').model_dump(mode='json')
    rule['rules'].append({'field': 'calendar_event', 'op': 'during', 'value': [OTHER]})
    got = asyncio.run(query._calendar_albums(NO_SESSION, PROJECT, {'a': (7, rule), 'b': (8, rule)}))
    assert len(fixture.asked) == 1
    assert sorted(fixture.asked[0]) == sorted([uuid.UUID(ENTRY), uuid.UUID(OTHER)])
    assert fixture.meanings == 1
    assert got['a'].album_key == 7
    assert got['a'].meanings_on is True
    assert got['a'].windows == {  # 2 h before the 16:00 start to 4 h after the 20:00 end
        ENTRY: (wall(2026, 6, 13, 14), wall(2026, 6, 14))
    }
    assert OTHER not in got['b'].windows


def test_no_calendar_album_named_reads_nothing(monkeypatch) -> None:
    fixture = _Fixture(monkeypatch)
    assert asyncio.run(query._calendar_albums(NO_SESSION, PROJECT, {})) == {}
    assert fixture.asked == []
    assert fixture.meanings == 0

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
from src.db.queries.library_filter import calendar, compile_rule, smart_album_clause
from src.db.queries.library_filter.objects import CalendarAlbumScope, LibraryScope
from src.db.repos.calendar_albums import EntryTimes
from src.domain.library_rules import RuleError
from src.domain.library_visibility import ActiveRule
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


# --- the album is a created output (step 3) ------------------------------------------------------------
BLOCK = ActiveRule(1, 'person', 'block', {'entity_key': 4}, person_key=4)
HIDE = ActiveRule(2, 'person', 'hide', {'entity_key': 5}, person_key=5)


def _album(
    rules: tuple[ActiveRule, ...] = (), *, key: int | None = 7, meanings: bool = False
) -> tuple[str, dict[str, Any]]:
    rule = _rule('during').model_dump(mode='json')
    scope = LibraryScope(
        project_id=PROJECT,
        location_policy='store',
        smart_album_rules={'album': rule},
        calendar_albums={'album': CalendarAlbumScope(key, {ENTRY: (LO, HI)}, meanings_on=meanings)},
        exclusion_rules=rules,
    )
    b = Binder()
    return smart_album_clause('album', scope, b), dict(b.params)


def test_an_album_applies_the_created_output_rules_to_every_photo() -> None:
    plain, _ = _album()
    assert 'photo_person' not in plain
    for rule in (BLOCK, HIDE):
        sql, params = _album((rule,))
        assert len(sql) > len(plain)
        assert [rule.person_key] in params.values()


def test_the_utility_test_covers_only_the_photos_the_rule_matched_so_an_added_photo_passes_it() -> (
    None
):
    sql, params = _album()
    window, pinned, utility, added = (
        sql.index('s.taken_local >='),
        sql.index(') OR EXISTS (SELECT 1 FROM smart_album_overrides o'),
        sql.index('NOT s.utility_by_metadata'),
        sql.rindex(') OR EXISTS (SELECT 1 FROM smart_album_overrides o'),
    )
    assert window < pinned < utility < added
    assert 'pinned' in params.values()
    assert "meaning_kind = 'utility'" not in sql
    assert "meaning_kind = 'utility'" in _album(meanings=True)[0]


def test_the_overrides_are_two_probes_of_the_primary_key_of_the_album() -> None:
    sql, params = _album()
    assert (
        sql.count('o.smart_album_key =') == 4
    )  # the three decisions and the reach of the added ones
    assert sql.count('o.photo_key = s.photo_key') == 3
    assert {'added', 'pinned', 'removed'} <= set(params.values())
    assert ' AND NOT EXISTS (SELECT 1 FROM smart_album_overrides o' in sql


# --- the reach: what lets a count stop at the window and the overrides instead of reading every photo --
# ``(matched OR pinned) AND ... OR added`` has an OR with a probe in it, so the planner cannot take a range
# of ``ix_photo_state_taken`` from it and every count read the whole library, each photo through the created
# output tests. The same test is led by a conjunct that is implied by it and that the planner can serve from
# the window's index and the album's primary key (BitmapOr).
REACH_PROBE = 's.photo_key = ANY(ARRAY(SELECT o.photo_key FROM smart_album_overrides o'


def _during_album_with(rule: dict[str, Any], *, candidates: bool = False) -> str:
    scope = LibraryScope(
        project_id=PROJECT,
        location_policy='store',
        smart_album_rules={'album': rule},
        calendar_albums={
            'album': CalendarAlbumScope(
                7, {ENTRY: (LO, HI)}, meanings_on=False, candidates=candidates
            )
        },
    )
    return smart_album_clause('album', scope, Binder())


def test_an_album_leads_with_its_reach_the_window_or_the_photos_the_person_or_the_machine_added() -> (
    None
):
    sql, params = _album()
    assert REACH_PROBE in sql
    reach = sql[: sql.index(REACH_PROBE)]
    assert reach.count('s.taken_local >=') == 1  # the window, ahead of every other test
    assert 'NOT s.utility_by_metadata' not in reach
    assert 'o.decision IN (' in sql
    assert {'added', 'pinned'} <= set(params.values())


def test_the_reach_is_a_conjunct_of_the_album_test_not_a_replacement_of_it() -> None:
    sql, _ = _album()
    assert sql.count('s.taken_local >=') == 2  # the reach and the rule
    assert sql.index(REACH_PROBE) < sql.index('NOT s.utility_by_metadata')
    assert ' AND NOT EXISTS (SELECT 1 FROM smart_album_overrides o' in sql


def test_an_entry_with_no_album_yet_reaches_its_window_only() -> None:
    sql, _ = _album(key=None)
    assert sql.count('s.taken_local >=') == 2
    assert REACH_PROBE not in sql


def test_the_candidates_of_an_album_are_already_a_range_and_take_no_reach() -> None:
    sql = _during_album_with(_rule('during').model_dump(mode='json'), candidates=True)
    assert REACH_PROBE not in sql


def test_only_a_rule_that_must_hold_a_during_takes_a_reach() -> None:
    year = {'field': 'year', 'op': 'in', 'value': ['2026']}
    during = {'field': 'calendar_event', 'op': 'during', 'value': [ENTRY]}
    assert REACH_PROBE in _during_album_with({'match': 'all', 'rules': [year, during]})
    for rule in (
        {'match': 'any', 'rules': [during, year]},
        {'match': 'none', 'rules': [during]},
        {'match': 'all', 'rules': [year]},
        {'match': 'all', 'rules': [{'group': {'match': 'all', 'rules': [during]}}]},
    ):
        assert REACH_PROBE not in _during_album_with(rule)


def test_an_entry_with_no_album_yet_has_no_overrides_to_read() -> None:
    sql, _ = _album(key=None)
    assert 'smart_album_overrides' not in sql
    assert 'OR FALSE' in sql


def test_an_album_has_no_quality_or_stack_test() -> None:
    sql, _ = _album((BLOCK,), meanings=True)
    assert 'blur' not in sql
    assert 'stack' not in sql.lower()


def test_a_smart_album_compiles_exactly_as_before() -> None:
    rule = {'match': 'all', 'rules': [{'field': 'year', 'op': 'in', 'value': ['2020']}]}
    scope = LibraryScope(
        project_id=PROJECT,
        location_policy='store',
        smart_album_rules={'plain': rule},
        exclusion_rules=(BLOCK,),
    )
    b, again = Binder(), Binder()
    assert smart_album_clause('plain', scope, b) == compile_rule(rule, scope, again)
    assert 'smart_album_overrides' not in smart_album_clause('plain', scope, Binder())


# --- a page of albums: the calendar albums are one correlated statement, planned once ----------------
def _page(rows: list[dict[str, Any]], **albums: CalendarAlbumScope) -> tuple[str, dict[str, Any]]:
    scope = LibraryScope(
        project_id=PROJECT,
        location_policy='store',
        smart_album_rules={r['smart_album_id']: r['rule'] for r in rows},
        calendar_albums=dict(albums),
        exclusion_rules=(BLOCK,),
    )
    return smart_albums.page_statement(scope, rows)


def _entry_row(name: str, key: int, rule: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        'smart_album_id': name,
        'kind': 'calendar_album',
        'rule': rule or _rule('during').model_dump(mode='json'),
        'smart_album_key': key,
    }


def _window_of(offset: int) -> CalendarAlbumScope:
    lo = LO + dt.timedelta(days=offset)
    return CalendarAlbumScope(None, {ENTRY: (lo, lo + dt.timedelta(days=1))}, meanings_on=True)


def test_the_calendar_albums_of_a_page_are_planned_once_whatever_their_number() -> None:
    few, _ = _page([_entry_row('a', 1)], a=_window_of(0))
    many, params = _page(
        [_entry_row(n, i) for i, n in enumerate('abcdefghij')],
        **{n: _window_of(i) for i, n in enumerate('abcdefghij')},
    )
    assert few == many
    assert 'UNION ALL' not in many
    assert 'LATERAL' in many
    assert params['cal_idx'] == list(range(10))
    assert params['cal_key'] == list(range(10))
    assert params['cal_lo'] == [LO + dt.timedelta(days=i) for i in range(10)]
    assert list(params.values()).count([BLOCK.person_key]) == 1  # the exclusion test is built once
    # four probes of the album's overrides (added, pinned, removed, the reach) in each of the three reads of the
    # test: the count and the two covers
    assert many.count('o.smart_album_key = a.album_key') == 12


def test_the_page_albums_test_reads_the_window_and_the_key_from_the_page_not_from_values() -> None:
    sql, params = _page([_entry_row('a', 7)], a=_window_of(0))
    assert 's.taken_local >= a.lo AND s.taken_local < a.hi' in sql
    assert LO not in params.values()
    assert 7 not in params.values()


def test_an_album_that_is_not_one_during_stays_an_arm_of_the_union_with_its_place_on_the_page() -> (
    None
):
    year = {'field': 'year', 'op': 'in', 'value': ['2026']}
    during = {'field': 'calendar_event', 'op': 'during', 'value': [ENTRY]}
    rows = [
        _entry_row('a', 1),
        _entry_row('b', 2, {'match': 'all', 'rules': [during, year]}),
    ]
    sql, params = _page(rows, a=_window_of(0), b=_window_of(0))
    assert sql.count(' UNION ALL ') == 1
    assert 'SELECT 1 AS i,' in sql
    assert params['cal_idx'] == [0]


def test_calendar_albums_with_the_candidates_flag_or_no_window_are_arms() -> None:
    gone = CalendarAlbumScope(None, {}, meanings_on=True)
    sql, params = _page([_entry_row('a', 1)], a=gone)
    assert 'cal_idx' not in params
    assert 'LATERAL' not in sql

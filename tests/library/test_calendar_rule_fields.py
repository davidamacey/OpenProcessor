"""The smart-album rule fields ``holiday`` and ``calendar_event``: stored days, accepted matches by key, and the save step
that works a holiday name out for the library's country."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _calendar_fakes import NO_SESSION, PROJECT, FakeTx

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import FAMILIES, calendar, compile_rule, family_of_rule_field
from src.db.queries.library_filter.exclusions import annual_condition
from src.db.queries.library_filter.objects import LibraryScope
from src.domain import holidays as hd
from src.domain.library_rules import RuleError, validate_rule
from src.services.library import rule_holidays, smart_albums


if TYPE_CHECKING:
    from src.domain.library_filter import LibraryFilterSpec
    from src.schemas.curation.library_rules import LibraryRule


SCOPE = LibraryScope(project_id=PROJECT, location_policy='store')
ENTRY = str(uuid.uuid4())


def _cond(field: str, op: str, value: Any) -> dict[str, Any]:
    return {'field': field, 'op': op, 'value': value}


def _built(field: str, op: str, value: Any) -> tuple[str, dict[str, Any]]:
    b = Binder()
    return calendar.condition(field, op, value, SCOPE, b), dict(b.params)


# --- the stored holiday value ------------------------------------------------------------------------


def test_a_holiday_value_is_its_name_and_its_days_and_reads_back() -> None:
    token = hd.holiday_token('Good Friday', [418, 403])
    assert token == 'Good Friday|418,403'
    assert hd.parse_holiday_token(token) == ('Good Friday', [403, 418])
    assert hd.parse_holiday_token('A|B|1225') == ('A|B', [1225])


@pytest.mark.parametrize(
    'token', ['Christmas Day', 'Christmas Day|', '|1225', 'X|abc', 'X|1301', 'X|1200', 'X|0']
)
def test_a_value_without_good_days_is_refused(token: str) -> None:
    with pytest.raises(ValueError, match='holiday'):
        hd.parse_holiday_token(token)


# --- the family ---------------------------------------------------------------------------------------


def test_the_two_fields_are_served_by_one_family_that_has_no_filter_field() -> None:
    assert FAMILIES['calendar'].fields == frozenset()
    for field in ('holiday', 'calendar_event'):
        assert family_of_rule_field(field) is FAMILIES['calendar']
    assert calendar.clauses(cast('LibraryFilterSpec', None), SCOPE, Binder()) == []


def test_a_holiday_condition_is_the_yearly_test_of_its_days_and_nothing_else() -> None:
    sql, params = _built('holiday', 'in', ['Christmas Day|1225', 'Good Friday|418,403'])
    b = Binder()
    assert sql == annual_condition([403, 418, 1225], b)
    assert list(params.values()) == [[403, 418, 1225]]


@pytest.mark.parametrize('value', [['Christmas Day'], [], 'x', ['Christmas Day|1225', '']])
def test_a_holiday_that_was_not_worked_out_refuses_the_rule(value: Any) -> None:
    with pytest.raises(ValueError, match=r'holiday|give between'):
        _built('holiday', 'in', value)


def test_an_accepted_match_is_read_by_the_entry_id_and_the_event_members_by_key() -> None:
    sql, params = _built('calendar_event', 'in', [ENTRY])
    assert "cm.state = 'accepted'" in sql
    assert 'calendar_matches cm' in sql
    assert 'm.entity_key = ANY(ARRAY(SELECT cm.event_entity_key' in sql
    assert 'taken_local' not in sql
    assert uuid.UUID(ENTRY) in params.values()


def test_a_phrase_is_looked_for_in_the_titles_of_visible_entries_with_no_wildcard() -> None:
    sql, params = _built('calendar_event', 'summary_contains', ['100% Anna_'])
    assert 'position(' in sql
    assert 'LIKE' not in sql.upper()
    assert 'c.visibility NOT IN' in sql
    assert '100% anna_' in params.values()
    assert {'private', 'confidential'} <= set(params.values())


@pytest.mark.parametrize(
    ('op', 'value'),
    [('in', ['not-a-uuid']), ('in', []), ('summary_contains', []), ('contains', [ENTRY])],
)
def test_a_calendar_condition_that_is_not_one_is_refused(op: str, value: Any) -> None:
    with pytest.raises(ValueError, match='calendar_event'):
        _built('calendar_event', op, value)


def test_the_phrases_and_ids_are_bounded() -> None:
    with pytest.raises(ValueError, match='give between'):
        _built('calendar_event', 'summary_contains', ['x'] * (calendar.MAX_VALUES + 1))


def test_a_rule_with_both_fields_compiles_through_the_registry() -> None:
    rule = {
        'match': 'any',
        'rules': [
            _cond('holiday', 'in', ['Christmas Day|1225']),
            _cond('calendar_event', 'summary_contains', ['birthday']),
        ],
    }
    validate_rule(
        rule, {r.field: r for f in FAMILIES.values() for r in f.rule_fields}, kind='smart_album'
    )
    sql = compile_rule(rule, SCOPE, Binder())
    assert ' OR ' in sql
    assert 'calendar_matches' in sql


# --- the save step --------------------------------------------------------------------------------------


class Place:
    def __init__(self) -> None:
        self.asked: list[str] = []

    async def subject(self, session: Any, project: Any, name: str) -> dict[str, Any]:
        self.asked.append(name)
        if name == 'No Such Day':
            raise ValueError('no holiday')
        return {'holiday': name.title(), 'days': [1225] if 'christ' in name.lower() else [101]}


@pytest.fixture
def place(monkeypatch: pytest.MonkeyPatch) -> Place:
    made = Place()
    monkeypatch.setattr(rule_holidays, 'holiday_subject', made.subject)
    return made


def _work(rule: dict[str, Any]) -> dict[str, Any]:
    return asyncio.run(rule_holidays.work_out(NO_SESSION, PROJECT, rule))


def test_a_name_is_replaced_by_its_name_and_days_in_every_group(place: Place) -> None:
    rule: dict[str, Any] = {
        'match': 'all',
        'rules': [
            _cond('holiday', 'in', ['christmas day', "new year's day"]),
            {
                'group': {
                    'match': 'any',
                    'rules': [
                        _cond('holiday', 'in', ['christmas day']),
                        _cond('year', 'in', ['2019']),
                    ],
                }
            },
        ],
    }
    done = _work(rule)
    assert done['rules'][0]['value'] == ['Christmas Day|1225', "New Year'S Day|101"]
    assert done['rules'][1]['group']['rules'][0]['value'] == ['Christmas Day|1225']
    assert done['rules'][1]['group']['rules'][1] == _cond('year', 'in', ['2019'])
    assert place.asked == ['christmas day', "new year's day"]
    assert rule['rules'][0]['value'] == ['christmas day', "new year's day"]


def test_a_value_that_already_holds_its_days_is_kept_and_asks_nothing(place: Place) -> None:
    rule = {'match': 'all', 'rules': [_cond('holiday', 'in', ['Christmas Day|1225'])]}
    assert _work(rule) == rule
    assert place.asked == []


def test_a_rule_with_no_holiday_is_returned_as_it_is(place: Place) -> None:
    rule = {'match': 'all', 'rules': [_cond('year', 'in', ['2019'])]}
    assert _work(rule) == rule
    assert place.asked == []


def test_a_name_the_library_cannot_name_refuses_the_save(place: Place) -> None:
    rule = {'match': 'all', 'rules': [_cond('holiday', 'in', ['No Such Day'])]}
    with pytest.raises(ValueError, match='no holiday'):
        _work(rule)


def test_the_shape_is_checked_before_a_holiday_is_worked_out(
    place: Place, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smart_albums, 'project_tx', FakeTx())
    bad = SimpleNamespace(
        model_dump=lambda mode: {'match': 'all', 'rules': [_cond('holiday', 'is', [1])]}
    )
    with pytest.raises(RuleError):
        asyncio.run(
            smart_albums.checked_rule(NO_SESSION, PROJECT, cast('LibraryRule', bad), 'smart_album')
        )
    assert place.asked == []


def test_a_good_rule_is_worked_out_after_it_is_checked(
    place: Place, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smart_albums, 'project_tx', FakeTx())
    good = SimpleNamespace(
        model_dump=lambda mode: {
            'match': 'all',
            'rules': [_cond('holiday', 'in', ['christmas day'])],
        }
    )
    done = asyncio.run(
        smart_albums.checked_rule(NO_SESSION, PROJECT, cast('LibraryRule', good), 'smart_album')
    )
    assert done['rules'][0]['value'] == ['Christmas Day|1225']

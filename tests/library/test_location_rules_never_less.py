"""A test that keeps photos out never keeps fewer out because the location policy was tightened, or set back to
``store`` afterwards (the rows the purge stripped or rounded stay that way): an exclusion rule, and a smart
album or filter rule that says "not in a place". The other way round a tightened policy finds nothing by a town."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import compile_rule, exclusions, smart_album_clause
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_visibility import ActiveRule


PROJECT = uuid.UUID(int=7)
TOWN = 2267057
LANDMARK = uuid.UUID(int=3)
TOWN_RULE = ActiveRule(1, 'place', 'hide', {'country_code': 'PT', 'locality': TOWN})
COUNTRY_RULE = ActiveRule(2, 'place', 'hide', {'country_code': 'PT'})
BOX_RULE = ActiveRule(3, 'place', 'hide', {'bbox': [-9.2345, 38.6789, -9.1234, 38.7654]})


def _scope(policy: str, **more: Any) -> LibraryScope:
    return LibraryScope(
        project_id=PROJECT, location_policy=policy, loaded_points={str(LANDMARK): True}, **more
    )


def _tested(rule: ActiveRule, policy: str) -> tuple[str, str, list[Any]]:
    """The rule's test of one photo, the photos it may take out of the views, and the values bound."""
    one, many = Binder(), Binder()
    tested = exclusions.predicate(rule, _scope(policy), one)
    hidden = exclusions.hidden_keys_sql([rule], _scope(policy), many)
    bound = [*one.params.values(), *many.params.values()]
    return tested, hidden, [v for v in bound if isinstance(v, float)]


# --- exclusion rules ------------------------------------------------------------------------------


def test_a_town_rule_still_covers_the_rows_that_keep_no_town_once_the_policy_is_set_back() -> None:
    tested, hidden, _ = _tested(TOWN_RULE, 'store')
    assert 'pp.geonames_id = ' in tested
    assert 'pp.geonames_id IS NULL' in tested
    assert 'xg.admin1_code' in tested
    assert 'xp.geonames_id = xg.geonames_id' in hidden
    assert 'xp.geonames_id IS NULL' in hidden


def test_a_town_rule_covers_the_region_where_no_town_is_kept() -> None:
    tested, hidden, _ = _tested(TOWN_RULE, 'store_coarse')
    assert 'xg.admin1_code' in tested
    assert 'pp.geonames_id' not in tested
    assert 'xp.admin1 = xg.admin1_code' in hidden
    assert 'xp.geonames_id' not in hidden


@pytest.mark.parametrize(
    'rule', [TOWN_RULE, COUNTRY_RULE, BOX_RULE], ids=['town', 'country', 'box']
)
def test_a_place_rule_covers_every_photo_under_drop(rule: ActiveRule) -> None:
    """No place is kept, so none can be proven outside the rule's (a place rule is refused while the policy
    is ``drop``; this is what a rule that is there all the same does)."""
    tested, hidden, bound = _tested(rule, 'drop')
    assert tested in ('TRUE', '(TRUE)')
    assert 'SELECT s.photo_key FROM photo_state s WHERE s.project_id' in hidden
    assert 'photo_places' not in hidden
    assert bound == []


def test_a_box_rule_covers_the_snapped_box_where_positions_are_rounded() -> None:
    tested, hidden, bound = _tested(BOX_RULE, 'store_coarse')
    assert 's.lat' in tested
    assert 's.lat' in hidden
    assert {-9.24, 38.67, -9.12, 38.77} <= set(bound)


def test_a_box_rule_still_covers_rounded_positions_once_the_policy_is_set_back() -> None:
    tested, hidden, bound = _tested(BOX_RULE, 'store')
    for sql in (tested, hidden):
        assert 'round(s.lat::numeric, 2)' in sql
        assert 'round(s.lon::numeric, 2)' in sql
    assert {-9.2345, 38.6789, -9.1234, 38.7654, -9.24, 38.67, -9.12, 38.77} <= set(bound)


# --- "not in a place" -------------------------------------------------------------------------------


def _not_in(key: str) -> dict[str, Any]:
    return {'match': 'all', 'rules': [{'field': 'place', 'op': 'contains_none', 'value': [key]}]}


def _none_of(key: str) -> dict[str, Any]:
    return {'match': 'none', 'rules': [{'field': 'place', 'op': 'contains_any', 'value': [key]}]}


@pytest.mark.parametrize('rule', [_not_in, _none_of], ids=['contains_none', 'match_none'])
def test_not_in_a_town_leaves_out_its_region_under_store_coarse(rule: Any) -> None:
    sql = compile_rule(rule(f'locality:{TOWN}'), _scope('store_coarse'), Binder())
    assert 'xg.admin1_code' in sql
    assert 'NOT FALSE' not in sql
    assert 'NOT (FALSE)' not in sql


@pytest.mark.parametrize('rule', [_not_in, _none_of], ids=['contains_none', 'match_none'])
def test_not_near_a_landmark_leaves_out_what_is_around_it_under_store_coarse(rule: Any) -> None:
    b = Binder()
    sql = compile_rule(rule(f'point:{LANDMARK}'), _scope('store_coarse'), b)
    assert 'geo_points' in sql
    assert 'point_gers_id' not in sql
    assert LANDMARK in b.params.values()


def test_not_in_a_country_still_reads_the_rows_under_store_coarse() -> None:
    sql = compile_rule(_not_in('country:PT'), _scope('store_coarse'), Binder())
    assert 'pp.country_code' in sql


@pytest.mark.parametrize('rule', [_not_in, _none_of], ids=['contains_none', 'match_none'])
@pytest.mark.parametrize('key', ['country:PT', f'locality:{TOWN}', f'point:{LANDMARK}'])
def test_not_in_a_place_finds_nothing_under_drop(rule: Any, key: str) -> None:
    """No photo keeps a place, so none can be shown to be outside it."""
    b = Binder()
    sql = compile_rule(rule(key), _scope('drop'), b)
    assert sql in ('(NOT TRUE)', 'NOT (TRUE)')
    assert b.params == {}


def test_in_a_place_finds_nothing_under_drop() -> None:
    rule = {
        'match': 'all',
        'rules': [{'field': 'place', 'op': 'contains_any', 'value': ['country:PT']}],
    }
    assert compile_rule(rule, _scope('drop'), Binder()) == '(FALSE)'


def test_not_in_a_town_leaves_out_the_rows_that_keep_no_town_once_the_policy_is_set_back() -> None:
    sql = compile_rule(_not_in(f'locality:{TOWN}'), _scope('store'), Binder())
    assert 'pp.geonames_id = ' in sql
    assert 'pp.geonames_id IS NULL' in sql


def test_in_a_town_stays_the_town_alone_under_store() -> None:
    rule = {
        'match': 'all',
        'rules': [{'field': 'place', 'op': 'contains_any', 'value': [f'locality:{TOWN}']}],
    }
    sql = compile_rule(rule, _scope('store'), Binder())
    assert 'pp.geonames_id = ' in sql
    assert 'IS NULL' not in sql


def test_a_rule_negated_twice_finds_nothing_by_a_town_under_store_coarse() -> None:
    twice = {'match': 'none', 'rules': [{'group': _not_in(f'locality:{TOWN}')}]}
    b = Binder()
    assert compile_rule(twice, _scope('store_coarse'), b) == 'NOT ((NOT FALSE))'
    assert b.params == {}


def test_a_saved_smart_album_that_says_not_in_a_town_leaves_out_its_region() -> None:
    scope = _scope('store_coarse', smart_album_rules={'a': _not_in(f'locality:{TOWN}')})
    sql = smart_album_clause('a', scope, Binder())
    assert 'xg.admin1_code' in sql

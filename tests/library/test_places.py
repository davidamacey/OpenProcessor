"""Places: the keys of the place filter, its clauses under each location policy, the country names."""

from __future__ import annotations

import uuid

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import FAMILIES, PENDING, filter_conjuncts, place
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.country_names import COUNTRY_NAMES, country_name
from src.domain.library_filter import LibraryFilterSpec
from src.domain.place_keys import parse_place_key


PROJECT = uuid.uuid4()


def _scope(policy: str | None = 'store') -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy=policy)


@pytest.mark.parametrize(
    ('key', 'level'),
    [('country:PT', 'country'), ('admin1:PT.14', 'admin1'), ('locality:2267057', 'locality')],
)
def test_a_key_parses_to_its_level_and_back(key: str, level: str) -> None:
    parsed = parse_place_key(key)
    assert parsed.level == level
    assert parsed.text == key


@pytest.mark.parametrize(
    'key', ['', 'country:pt', 'country:PRT', 'admin1:PT', 'locality:abc', 'locality:0', 'town:5']
)
def test_a_malformed_key_is_refused_naming_the_field(key: str) -> None:
    with pytest.raises(ValueError, match='place:'):
        parse_place_key(key)


def test_place_and_text_are_served_families_not_pending() -> None:
    assert {'place', 'text'} <= set(FAMILIES)
    assert 'place' not in PENDING
    assert 'text' not in PENDING
    assert 'people' in PENDING  # lane L-P2 fills it


def test_a_place_filter_is_an_exists_on_the_photo_places_row_with_bound_values() -> None:
    f = LibraryFilterSpec(place=('country:PT', 'admin1:ES.07', 'locality:3117735'))
    scope = _scope()
    binder = Binder()
    [clause] = place.clauses(f, scope, binder)
    assert clause.startswith(
        'EXISTS (SELECT 1 FROM photo_places pp WHERE pp.photo_key = s.photo_key'
    )
    assert 'pp.project_id = s.project_id' in clause
    assert 'PT' not in clause  # values travel bound
    assert sorted(map(str, binder.params.values())) == ['07', '3117735', 'ES', 'PT']
    assert ' OR ' in clause


def test_place_in_the_conjuncts_of_the_library_filter() -> None:
    where = filter_conjuncts(LibraryFilterSpec(place=('country:PT',)), _scope(), Binder())
    assert any('photo_places' in w for w in where)


def test_no_place_is_served_under_drop() -> None:
    where = filter_conjuncts(LibraryFilterSpec(place=('country:PT',)), _scope('drop'), Binder())
    assert 'FALSE' in where
    assert not any('photo_places' in w for w in where)


def test_a_place_rule_none_of_is_the_negation() -> None:
    clause = place.condition('place', 'contains_none', ['country:PT'], _scope(), Binder())
    assert clause.startswith('NOT EXISTS')


def test_a_place_value_that_is_not_a_list_of_keys_is_refused() -> None:
    for value in ('country:PT', [], [1]):
        with pytest.raises(ValueError, match='place'):
            place.condition('place', 'contains_any', value, _scope(), Binder())


def test_country_names_come_from_the_table_and_an_unknown_code_stays_a_code() -> None:
    assert country_name('PT') == 'Portugal'
    assert country_name('ZZ') == 'ZZ'
    assert len(COUNTRY_NAMES) >= 240
    assert all(len(code) == 2 and code.isupper() for code in COUNTRY_NAMES)

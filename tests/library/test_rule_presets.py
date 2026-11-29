"""Ready-made rules: each is a rule of the served grammar, its list is the flat filter's list, and a preset
whose field the library does not serve is left out."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.queries.library_filter import LibraryScope, rule_fields
from src.db.queries.library_filter.meanings import UTILITY_MEMBER_SQL, UTILITY_SQL
from src.domain import rule_presets
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import RuleError, validate_rule
from src.services.library import query, smart_albums


SCOPE = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
FLAT: dict[str, dict[str, Any]] = {
    'no_place': {'has_location': False},
    'no_album': {'not_in_album': True},
    'on_this_day': {'on_this_day': True},
}
SERVED = ['no_place', 'no_album', 'on_this_day', 'screenshots', 'favourites_no_keyword']
NEW_FIELDS = ('not_in_album', 'has_keyword', 'utility')


def _conjuncts(spec: query.ListSpec) -> tuple[str, ...]:
    where = query.build(SCOPE, spec).where
    return where[2:]  # after the project and the visibility list


def test_the_served_presets_are_the_five_the_grammar_can_say() -> None:
    served = rule_presets.served(rule_fields())
    assert [p.preset_id for p in served] == SERVED


def test_a_video_preset_is_not_offered_because_a_photo_list_holds_no_video() -> None:
    assert 'videos' not in [p.preset_id for p in rule_presets.PRESETS]
    assert 'media_kind' not in rule_fields()


@pytest.mark.parametrize('field', NEW_FIELDS)
def test_the_new_rule_fields_are_served_as_yes_or_no_fields(field: str) -> None:
    row = rule_fields()[field]
    assert (row.value_kind, row.operators) == ('bool', ('is',))


def _compiled(field: str, value: Any) -> str:
    rule = {'match': 'all', 'rules': [{'field': field, 'op': 'is', 'value': value}]}
    return _conjuncts(query.ListSpec(LibraryFilterSpec(), rule=rule))[-1]


def test_not_in_album_probes_the_subject_index_for_an_album_membership() -> None:
    held = _compiled('not_in_album', False)
    assert "e.kind = 'album'" in held
    assert 'm.subject_key = s.photo_key' in held
    assert _compiled('not_in_album', True) == f'(NOT {held[1:-1]})'


def test_has_keyword_probes_the_subject_index_for_a_keyword_membership() -> None:
    held = _compiled('has_keyword', True)
    assert "es.kind = 'keyword'" in held
    assert 'm.subject_key = s.photo_key' in held
    assert _compiled('has_keyword', False) == f'(NOT {held[1:-1]})'


def test_utility_is_the_meaning_probe_or_the_metadata_flag() -> None:
    held = f'({UTILITY_MEMBER_SQL} OR s.utility_by_metadata)'
    assert _compiled('utility', True) == f'({held})'
    assert _compiled('utility', False) == f'(NOT {held})'
    assert UTILITY_SQL.startswith(f'NOT {UTILITY_MEMBER_SQL} AND ')


@pytest.mark.parametrize('field', NEW_FIELDS)
def test_a_new_field_refuses_a_value_that_is_not_yes_or_no(field: str) -> None:
    rule = {'match': 'all', 'rules': [{'field': field, 'op': 'is', 'value': 'yes'}]}
    with pytest.raises(RuleError):
        validate_rule(rule, rule_fields(), kind='smart_album')


@pytest.mark.parametrize('preset_id', FLAT)
def test_a_preset_is_a_valid_rule_and_lists_what_the_same_flat_filter_lists(
    preset_id: str,
) -> None:
    preset = next(p for p in rule_presets.served(rule_fields()) if p.preset_id == preset_id)
    validate_rule(preset.rule, rule_fields(), kind='smart_album')
    as_rule = _conjuncts(query.ListSpec(LibraryFilterSpec(), rule=preset.rule))
    as_flat = _conjuncts(query.ListSpec(LibraryFilterSpec(**FLAT[preset_id])))
    # a one-condition rule is the flat term inside one more pair of brackets
    assert as_rule == tuple(f'({term})' for term in as_flat)


def test_a_preset_naming_a_field_the_library_does_not_serve_is_left_out() -> None:
    wanted = rule_presets.PRESETS[0]
    others = {name: row for name, row in rule_fields().items() if name != 'has_location'}
    assert wanted.preset_id not in [p.preset_id for p in rule_presets.served(others)]
    assert rule_presets.served({}) == []


def test_the_route_serves_the_titles_and_help_lines_of_the_served_presets() -> None:
    answer = smart_albums.rule_presets()
    assert [p.preset_id for p in answer.presets] == SERVED
    for p in answer.presets:
        assert p.title.strip()
        assert p.help.strip()
        assert p.rule.match == 'all'


def test_a_preset_is_the_rule_written_by_hand() -> None:
    by_id = {p.preset_id: p for p in rule_presets.served(rule_fields())}
    hand = {'match': 'all', 'rules': [{'field': 'utility', 'op': 'is', 'value': True}]}
    assert by_id['screenshots'].rule == hand
    assert by_id['favourites_no_keyword'].rule == {
        'match': 'all',
        'rules': [
            {'field': 'favourite', 'op': 'is', 'value': True},
            {'field': 'has_keyword', 'op': 'is', 'value': False},
        ],
    }
    for preset in by_id.values():
        validate_rule(preset.rule, rule_fields(), kind='smart_album')
        assert _conjuncts(query.ListSpec(LibraryFilterSpec(), rule=preset.rule))


def _plain(rule: Any) -> dict[str, Any]:
    return rule.model_dump(mode='json')


def test_saving_a_preset_goes_through_the_smart_album_check() -> None:
    for p in smart_albums.rule_presets().presets:
        assert smart_albums.check_rule(p.rule, 'smart_album') == _plain(p.rule)

"""Ready-made rules: each is a rule of the served grammar, its list is the flat filter's list, and a preset
whose field the library does not serve is left out."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.queries.library_filter import LibraryScope, rule_fields
from src.domain import rule_presets
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import validate_rule
from src.services.library import query, smart_albums


SCOPE = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
FLAT: dict[str, dict[str, Any]] = {
    'no_place': {'has_location': False},
    'on_this_day': {'on_this_day': True},
}


def _conjuncts(spec: query.ListSpec) -> tuple[str, ...]:
    where = query.build(SCOPE, spec).where
    return where[2:]  # after the project and the visibility list


def test_the_served_presets_are_the_two_the_grammar_can_say() -> None:
    served = rule_presets.served(rule_fields())
    assert [p.preset_id for p in served] == ['no_place', 'on_this_day']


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
    assert [p.preset_id for p in answer.presets] == ['no_place', 'on_this_day']
    for p in answer.presets:
        assert p.title.strip()
        assert p.help.strip()
        assert p.rule.match == 'all'


def _plain(rule: Any) -> dict[str, Any]:
    return rule.model_dump(mode='json')


def test_saving_a_preset_goes_through_the_smart_album_check() -> None:
    for p in smart_albums.rule_presets().presets:
        assert smart_albums.check_rule(p.rule, 'smart_album') == _plain(p.rule)

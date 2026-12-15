"""The interface-preference wire models: an allow-list of keys with a shape for each value, in the request
that writes them and the answer that serves them (offline)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from src.domain import ui_preferences as rules
from src.schemas.curation.accounts import (
    SidebarPreferences,
    TileSizeRungs,
    UiPreferences,
    UiPreferencesPatch,
)


def test_the_answer_names_every_family_the_rules_know() -> None:
    assert tuple(TileSizeRungs.model_fields) == rules.TILE_FAMILIES


def test_the_default_document_is_a_valid_answer() -> None:
    answer = UiPreferences.model_validate(rules.read({}))
    assert answer.tile_size.search == rules.DEFAULT_TILE_RUNG
    assert answer.sidebar.collapsed_groups == []


def test_the_example_is_a_valid_answer_and_a_valid_change() -> None:
    answer_extra: Any = UiPreferences.model_config['json_schema_extra']
    patch_extra: Any = UiPreferencesPatch.model_config['json_schema_extra']
    answer_example = answer_extra['examples'][0]
    patch_example = patch_extra['examples'][0]
    assert isinstance(UiPreferences.model_validate(answer_example), UiPreferences)
    assert isinstance(UiPreferencesPatch.model_validate(patch_example), UiPreferencesPatch)


@pytest.mark.parametrize(
    'body',
    [
        {'tile_size': {'search': 4}},
        {'tile_size': {'timeline': 0, 'people': 3}},
        {'sidebar': {'collapsed_groups': []}},
        {'sidebar': {'collapsed_groups': ['utilities', 'server']}},
        {'tile_size': {'search': 1}, 'sidebar': {'collapsed_groups': ['a']}},
    ],
)
def test_a_change_inside_the_list_is_accepted(body: dict[str, object]) -> None:
    patch = UiPreferencesPatch.model_validate(body)
    assert patch.model_dump(mode='json', exclude_unset=True) == body


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'tile_size': {}},
        {'tile_size': {'search': None}},
        {'sidebar': {}},
        {'tile_size': {'search': 5}},
        {'tile_size': {'search': -1}},
        {'tile_size': {'search': 'big'}},
        {'tile_size': {'search': 2.5}},
        {'tile_size': {'banner': 2}},
        {'theme': 'dark'},
        {'sidebar': {'collapsed_groups': 'tools'}},
        {'sidebar': {'collapsed_groups': ['Tools']}},
        {'sidebar': {'collapsed_groups': ['has space']}},
        {'sidebar': {'collapsed_groups': ['a', 'a']}},
        {'sidebar': {'collapsed_groups': [f'g{i}' for i in range(rules.MAX_SIDEBAR_GROUPS + 1)]}},
        {'sidebar': {'open': True}},
    ],
)
def test_a_key_outside_the_list_or_a_value_of_the_wrong_shape_is_refused(
    body: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        UiPreferencesPatch.model_validate(body)


def test_the_answer_refuses_a_rung_outside_the_ladder() -> None:
    with pytest.raises(ValidationError):
        TileSizeRungs.model_validate(dict.fromkeys(rules.TILE_FAMILIES, rules.TILE_RUNGS))


def test_the_sidebar_answer_bounds_its_list() -> None:
    with pytest.raises(ValidationError):
        SidebarPreferences.model_validate(
            {'collapsed_groups': [f'g{i}' for i in range(rules.MAX_SIDEBAR_GROUPS + 1)]}
        )

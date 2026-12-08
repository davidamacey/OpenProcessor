"""The interface preferences' rules: what a stored document reads as and how a change merges into it
(pure, offline). The wire models that refuse a key outside the list are in ``test_ui_preferences_wire``."""

from __future__ import annotations

import pytest

from src.domain import ui_preferences as prefs


def test_a_person_who_never_chose_reads_the_defaults() -> None:
    stored_values: list[object] = [{}, None, [], 'x', {'tile_size': 'big'}]
    for stored in stored_values:
        got = prefs.read(stored)
        assert got['tile_size'] == dict.fromkeys(prefs.TILE_FAMILIES, 2)
        assert got['sidebar'] == {'collapsed_groups': []}


def test_a_stored_valid_value_overrides_its_default() -> None:
    got = prefs.read(
        {'tile_size': {'search': 4, 'people': 0}, 'sidebar': {'collapsed_groups': ['tools']}}
    )
    assert (got['tile_size']['search'], got['tile_size']['people']) == (4, 0)
    assert got['tile_size']['timeline'] == 2
    assert got['sidebar']['collapsed_groups'] == ['tools']


@pytest.mark.parametrize('bad', [5, -1, 'big', True, None, 2.5, [2]])
def test_a_stored_rung_outside_the_ladder_reads_as_the_default(bad: object) -> None:
    assert prefs.read({'tile_size': {'search': bad}})['tile_size']['search'] == 2


@pytest.mark.parametrize(
    'bad',
    [
        'tools',
        [3],
        ['Tools'],
        ['a b'],
        ['x' * 40],
        ['a', 'a'],
        [f'g{i}' for i in range(prefs.MAX_SIDEBAR_GROUPS + 1)],
    ],
)
def test_stored_sidebar_groups_of_the_wrong_shape_read_as_none_folded(bad: object) -> None:
    assert prefs.read({'sidebar': {'collapsed_groups': bad}})['sidebar']['collapsed_groups'] == []


def test_a_key_outside_the_list_is_never_read_back() -> None:
    got = prefs.read({'tile_size': {'banner': 3}, 'theme': 'dark'})
    assert set(got) == {'tile_size', 'sidebar'}
    assert 'banner' not in got['tile_size']


def test_a_change_writes_the_keys_named_and_keeps_every_other() -> None:
    stored: dict[str, dict[str, object]] = {
        'tile_size': {'search': 4},
        'sidebar': {'collapsed_groups': ['tools']},
    }
    got = prefs.merged(stored, {'tile_size': {'people': 0}})
    assert got['tile_size']['search'] == 4
    assert got['tile_size']['people'] == 0
    assert got['sidebar']['collapsed_groups'] == ['tools']


def test_a_change_to_a_list_replaces_it() -> None:
    got = prefs.merged(
        {'sidebar': {'collapsed_groups': ['a', 'b']}}, {'sidebar': {'collapsed_groups': ['c']}}
    )
    assert got['sidebar']['collapsed_groups'] == ['c']
    assert (
        prefs.merged({}, {'sidebar': {'collapsed_groups': []}})['sidebar']['collapsed_groups'] == []
    )


def test_a_change_does_not_alter_the_defaults() -> None:
    prefs.merged({}, {'tile_size': {'search': 4}})
    assert prefs.DEFAULTS['tile_size']['search'] == 2

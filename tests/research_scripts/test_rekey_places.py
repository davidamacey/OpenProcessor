"""rekey_places: a town resolves by its name to one key, or the script names it and stops."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from scripts.research.sentence_parser import rekey_places as rk


if TYPE_CHECKING:
    from pathlib import Path


class FakeStack:
    def __init__(self, towns: dict[str, list[str]], understood: dict[str, list[dict[str, Any]]]):
        self.towns = towns
        self.understood = understood

    def get(self, path: str, **query: Any) -> dict[str, Any]:
        if path == '/library/places':
            places = [{'key': k, 'name': n} for n, keys in self.towns.items() for k in keys]
            return {'places': places, 'next_cursor': None}
        return {'chips': self.understood.get(query['q'], [])}


def chip(chip_id: str, *alternatives: str) -> dict[str, Any]:
    return {
        'kind': 'place',
        'chip_id': chip_id,
        'alternatives': [{'chip_id': a} for a in alternatives],
    }


def test_the_library_lists_the_town_and_understand_agrees_or_reads_a_region_first():
    stack = FakeStack(
        {
            'Rome': ['locality:3169070'],
            'Berlin': ['locality:2950159'],
            'Reykjavík': ['locality:3413829'],
        },
        {
            'Rome': [chip('place:locality:3169070')],
            'Berlin': [chip('place:admin1:DE.16', 'place:locality:2950159')],
        },
    )
    keys, problems = rk.resolve(stack, ['Rome', 'Berlin', 'Reykjavik'])  # type: ignore[arg-type]
    assert problems == []
    assert keys == {
        'Rome': 'locality:3169070',
        'Berlin': 'locality:2950159',
        'Reykjavik': 'locality:3413829',
    }


def test_a_missing_an_ambiguous_and_a_disagreeing_name_do_not_resolve():
    stack = FakeStack(
        {'Paris': ['locality:1', 'locality:2'], 'Rome': ['locality:3169070']},
        {'Rome': [chip('place:locality:999')]},
    )
    keys, problems = rk.resolve(stack, ['Tokyo', 'Paris', 'Rome'])  # type: ignore[arg-type]
    assert keys == {}
    assert [p.split(':')[0] for p in problems] == ["'Tokyo'", "'Paris'", "'Rome'"]


def test_rewrite_changes_only_the_keys_and_leaves_an_unresolved_town(tmp_path: Path):
    for name in rk.SET_FILES:
        (tmp_path / name).write_text('{"a": "locality:1", "b": "locality:2", "c": "locality:3"}\n')
    counts = rk.rewrite(
        tmp_path,
        {'locality:1': 'locality:2', 'locality:2': 'locality:5'},
        {'locality:1', 'locality:2', 'locality:3'},
    )
    assert counts['vocabulary.json'] == 3
    assert json.loads((tmp_path / 'sentences_tune.jsonl').read_text()) == {
        'a': 'locality:2',
        'b': 'locality:5',
        'c': 'locality:3',
    }


def test_a_name_with_no_town_takes_its_region_only_behind_the_flag():
    stack = FakeStack(
        {'Rome': ['locality:3169070']},
        {
            'Prague': [chip('place:admin1:CZ.52')],
            'Paris': [chip('place:admin1:FR.11', 'place:locality:1')],
        },
    )
    keys, problems = rk.resolve(stack, ['Prague'])  # type: ignore[arg-type]
    assert keys == {}
    assert len(problems) == 1
    keys, problems = rk.resolve(stack, ['Prague'], region_fallback=True)  # type: ignore[arg-type]
    assert (keys, problems) == ({'Prague': 'admin1:CZ.52'}, [])


def test_the_region_fallback_refuses_a_name_the_product_reads_two_ways_or_not_as_a_place():
    stack = FakeStack(
        {},
        {
            'Paris': [chip('place:admin1:FR.11', 'place:locality:1')],
            'Anna': [{'kind': 'person', 'chip_id': 'person:1', 'alternatives': []}],
        },
    )
    keys, problems = rk.resolve(stack, ['Paris', 'Anna', 'Nowhere'], region_fallback=True)  # type: ignore[arg-type]
    assert keys == {}
    assert len(problems) == 3


def test_rewrite_gives_a_region_key_its_kind(tmp_path: Path):
    for name in rk.SET_FILES:
        (tmp_path / name).write_text(
            '{"key": "locality:1",\n "kind": "locality", "n": "locality:1", "m": "locality:2"}\n'
        )
    rk.rewrite(tmp_path, {'locality:1': 'admin1:CZ.52'}, {'locality:1', 'locality:2'})
    assert json.loads((tmp_path / 'vocabulary.json').read_text()) == {
        'key': 'admin1:CZ.52',
        'kind': 'admin1',
        'n': 'admin1:CZ.52',
        'm': 'locality:2',
    }
    assert json.loads((tmp_path / 'sentences_tune.jsonl').read_text())['kind'] == 'locality'


def test_a_region_takes_the_key_the_product_serves_for_its_name_in_the_same_country():
    stack = FakeStack(
        {},
        {
            'Hokkaido': [chip('place:admin1:JP.12')],
            'Bern': [chip('place:admin1:CH.BE', 'place:locality:2661552')],
            'Japan': [chip('place:country:JP')],
        },
    )
    places = [
        {'key': 'admin1:JP.01', 'kind': 'admin1', 'name': 'Hokkaido'},
        {'key': 'admin1:CH.BE', 'kind': 'admin1', 'name': 'Bern'},
        {'key': 'country:JP', 'kind': 'country', 'name': 'Japan'},
    ]
    keys, problems = rk.resolve_regions(stack, places)  # type: ignore[arg-type]
    assert problems == []
    assert keys == {
        'admin1:JP.01': 'admin1:JP.12',
        'admin1:CH.BE': 'admin1:CH.BE',
        'country:JP': 'country:JP',
    }


def test_a_region_read_first_as_its_same_named_town_resolves_through_the_alternative():
    # town-first ranking (lane c10-town): "Bern" is the town, the canton is its alternative
    stack = FakeStack({}, {'Bern': [chip('place:locality:2661552', 'place:admin1:CH.BE')]})
    places = [{'key': 'admin1:CH.BE', 'kind': 'admin1', 'name': 'Bern'}]
    keys, problems = rk.resolve_regions(stack, places)  # type: ignore[arg-type]
    assert (keys, problems) == ({'admin1:CH.BE': 'admin1:CH.BE'}, [])


def test_a_region_the_product_does_not_read_or_reads_in_another_country_does_not_resolve():
    stack = FakeStack({}, {'Tyrol': [chip('place:admin1:IT.17')]})
    places = [
        {'key': 'admin1:AT.05', 'kind': 'admin1', 'name': 'Tyrol'},
        {'key': 'admin1:FR.93', 'kind': 'admin1', 'name': 'Provence'},
    ]
    keys, problems = rk.resolve_regions(stack, places)  # type: ignore[arg-type]
    assert keys == {}
    assert len(problems) == 2


def test_rewrite_changes_a_region_key_beside_a_town_key(tmp_path: Path):
    for name in rk.SET_FILES:
        (tmp_path / name).write_text(
            '["admin1:JP.01", "admin1:JP.012", "locality:7", "country:JP"]\n'
        )
    rk.rewrite(
        tmp_path,
        {'admin1:JP.01': 'admin1:JP.12'},
        {'admin1:JP.01', 'admin1:JP.012', 'locality:7', 'country:JP'},
    )
    assert json.loads((tmp_path / 'sentences_tune.jsonl').read_text()) == [
        'admin1:JP.12',
        'admin1:JP.012',
        'locality:7',
        'country:JP',
    ]

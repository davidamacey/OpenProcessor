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

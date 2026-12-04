"""The sentence sets name a town by the key the product builds, ``locality:<GeoNames id>``; a town the library
lacks by the region the product serves for the name."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.research.sentence_parser import score
from src.domain.place_keys import locality_key, parse_place_key


FIXTURE = Path(__file__).parent / 'fixtures' / 'sentence_set_geonames.json'
SET_FILES = (
    'sentences_heldout.jsonl',
    'sentences_tune.jsonl',
    'questions_expected_heldout.jsonl',
    'questions_expected_tune.jsonl',
)


def _geonames() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _places() -> list[dict]:
    return json.loads((score.SETS / 'vocabulary.json').read_text(encoding='utf-8'))['places']


@pytest.mark.parametrize('place', _places(), ids=lambda p: f'{p["kind"]}:{p["name"]}')
def test_a_place_is_the_key_the_product_serves_for_its_name(place):
    known = _geonames()
    level = parse_place_key(place['key']).level
    assert place['kind'] == level
    if place['name'] in known['not_served']:
        # The product has no alias for "Provence" (a gap sent to the product owner), so no served key exists to
        # compare; the key is GeoNames' admin1 code of Provence-Alpes-Cote d'Azur.
        assert place['key'] == known['not_served'][place['name']]
    elif level == 'locality':
        assert place['key'] == locality_key(known['towns'][place['name']])
    else:
        assert place['key'] == known['regions'][place['name']]


def test_every_place_of_the_vocabulary_is_checked_once():
    known = _geonames()
    names = [p['name'] for p in _places()]
    expected = [*known['towns'], *known['regions'], *known['not_served']]
    assert sorted(names) == sorted(expected)


@pytest.mark.parametrize('name', SET_FILES)
def test_a_locality_key_in_a_set_is_a_key_of_the_vocabulary(name):
    keys = {p['key'] for p in _places()}
    text = (score.SETS / name).read_text(encoding='utf-8')
    assert set(re.findall(r'locality:\d+', text)) <= keys

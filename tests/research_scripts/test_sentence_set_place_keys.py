"""The sentence sets name a town by the key the product builds, ``locality:<GeoNames id>``."""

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


def _towns() -> list[dict]:
    vocabulary = json.loads((score.SETS / 'vocabulary.json').read_text(encoding='utf-8'))
    return [p for p in vocabulary['places'] if p['kind'] == 'locality']


@pytest.mark.parametrize('town', _towns(), ids=lambda p: p['name'])
def test_a_town_key_is_a_locality_key_and_the_geonames_one_where_the_library_holds_the_town(town):
    assert parse_place_key(town['key']).level == 'locality'
    known = _geonames()
    if town['name'] not in known['not_in_library']:
        assert town['key'] == locality_key(known['towns'][town['name']])


def test_every_town_of_the_vocabulary_is_checked_or_listed_as_not_in_the_library():
    known = _geonames()
    names = {p['name'] for p in _towns()}
    assert names == set(known['towns']) | set(known['not_in_library'])


@pytest.mark.parametrize('name', SET_FILES)
def test_a_locality_key_in_a_set_is_a_key_of_the_vocabulary(name):
    keys = {p['key'] for p in _towns()}
    text = (score.SETS / name).read_text(encoding='utf-8')
    assert set(re.findall(r'locality:\d+', text)) <= keys

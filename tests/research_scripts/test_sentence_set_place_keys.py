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


def _towns() -> list[dict]:
    """The places the fixture names: the towns and the regions that stand for a town the library lacks."""
    regions = _geonames()['regions']
    return [p for p in _places() if p['kind'] == 'locality' or p['name'] in regions]


@pytest.mark.parametrize('town', _towns(), ids=lambda p: p['name'])
def test_a_town_is_the_geonames_key_the_product_builds_or_the_region_it_serves_for_the_name(town):
    known = _geonames()
    level = parse_place_key(town['key']).level
    assert town['kind'] == level
    if town['name'] in known['regions']:
        assert town['key'] == known['regions'][town['name']]
        assert level == 'admin1'
    else:
        assert town['key'] == locality_key(known['towns'][town['name']])


def test_every_place_of_the_vocabulary_is_checked_once():
    known = _geonames()
    names = {p['name'] for p in _towns()}
    assert names == set(known['towns']) | set(known['regions'])
    assert not set(known['towns']) & set(known['regions'])


@pytest.mark.parametrize('name', SET_FILES)
def test_a_locality_key_in_a_set_is_a_key_of_the_vocabulary(name):
    keys = {p['key'] for p in _places()}
    text = (score.SETS / name).read_text(encoding='utf-8')
    assert set(re.findall(r'locality:\d+', text)) <= keys

"""The candidate utility phrases (``examples/meanings/candidates/utility.json``): valid for the meaning body, not shipped."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.bench import library_eval_utility as lu
from src.schemas.curation.meaning_set import MAX_PHRASE_CHARS, MeaningEntry


ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = ROOT / 'examples' / 'meanings' / 'candidates' / 'utility.json'
SHIPPED = ROOT / 'examples' / 'meanings' / 'default.json'


def _shipped_utility() -> dict[str, dict[str, object]]:
    return {
        m['name']: m for m in json.loads(SHIPPED.read_text())['meanings'] if m['kind'] == 'utility'
    }


def test_the_candidates_cover_the_five_shipped_utility_meanings() -> None:
    assert set(lu.load_profile(CANDIDATES)) == set(_shipped_utility())


def test_every_variant_is_a_valid_phrase_list_for_its_meaning() -> None:
    shipped = _shipped_utility()
    for variant in lu.variants_of('cand', lu.load_profile(CANDIDATES)):
        for name, phrases in variant.phrases.items():
            assert all(len(p) <= MAX_PHRASE_CHARS for p in phrases)
            MeaningEntry.model_validate({**shipped[name], 'phrases': phrases})


def test_the_candidates_base_phrases_are_the_shipped_ones() -> None:
    profile = lu.load_profile(CANDIDATES)
    assert {n: e['phrases'] for n, e in profile.items()} == {
        n: m['phrases'] for n, m in _shipped_utility().items()
    }


def test_the_draft_has_twenty_phrases_and_the_whiteboard_room_scenes_are_flagged() -> None:
    profile = lu.load_profile(CANDIDATES)
    base = sum(len(e['phrases']) for e in profile.values())
    flagged = sum(len(w) for e in profile.values() for w in e['flagged'].values())
    assert (base, flagged) == (18, 2)
    assert list(profile['whiteboard']['flagged']) == ['room_scenes']
    assert [n for n, e in profile.items() if e['flagged']] == ['whiteboard']
    assert len({p for e in profile.values() for p in e['phrases']}) == base

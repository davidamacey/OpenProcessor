"""The served sentences about a translated search (src/domain/understand_words.py, ``search_language``)."""

from __future__ import annotations

import pytest

from src.domain.understand_words import WORDS


KEYS = ('translated', 'not_chosen', 'off', 'no_model', 'not_json', 'not_on_host', 'failed')


def test_every_note_the_search_can_serve_has_a_sentence() -> None:
    served = WORDS['en']['search_language']
    assert isinstance(served, dict)
    assert set(served) == set(KEYS)


@pytest.mark.parametrize('key', KEYS)
def test_a_note_names_only_the_fields_the_search_fills(key: str) -> None:
    served = WORDS['en']['search_language']
    assert isinstance(served, dict)
    text = str(served[key]).format(language='Spanish', english='the beach')
    assert '{' not in text
    assert text.endswith('.')

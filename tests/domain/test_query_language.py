"""Which language a typed search is in (src/domain/query_language.py).

The rules (the Han rule, what is chosen, what is unsure) run against a stand-in detector. The groups that
need Lingua itself (English stays English, short foreign words, phrases) skip where it is not installed;
the API image pins ``lingua-language-detector``.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain import query_language as ql
from src.domain.query_language import Detected, query_language


CASES = json.loads(
    (Path(__file__).parent / 'data' / 'query_language_cases.json').read_text('utf-8')
)
FIVE = ('es', 'fr', 'de', 'pt', 'zh')


def _language(code: str) -> Any:
    return SimpleNamespace(iso_code_639_1=SimpleNamespace(name=code.upper()))


def _stand_in(
    monkeypatch: pytest.MonkeyPatch,
    answer: str | None,
    confidences: dict[str, float] | None = None,
) -> list[int]:
    """A detector that answers ``answer`` to ``detect_language_of`` and ``confidences`` (a code to a
    probability, best first, as Lingua sorts them) to ``compute_language_confidence_values``."""
    bands: list[int] = []
    values = [
        SimpleNamespace(language=_language(code), value=value)
        for code, value in (confidences or {'en': 1.0}).items()
    ]

    def detector(band: int) -> Any:
        bands.append(band)
        found = None if answer is None else _language(answer)
        return SimpleNamespace(
            detect_language_of=lambda _text: found,
            compute_language_confidence_values=lambda _text: values,
        )

    monkeypatch.setattr(ql, '_detector', detector)
    return bands


def test_nothing_chosen_is_english_and_no_detector_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bands = _stand_in(monkeypatch, 'es')
    assert query_language('la playa', []) == Detected('en', chosen=True)
    assert query_language('安娜', ()) == Detected('en', chosen=True)
    assert bands == []


@pytest.mark.parametrize('text', ['', '   ', '2019', '12 34', '...'])
def test_a_text_without_letters_is_english(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    _stand_in(monkeypatch, 'es')
    assert query_language(text, FIVE) == Detected('en', chosen=True)


@pytest.mark.parametrize('text', ['安娜', '海边', '去年', '猫', '安娜 海边', '2019年'])
def test_a_text_of_ideographs_is_chinese_with_no_detector(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    bands = _stand_in(monkeypatch, None)
    assert query_language(text, FIVE) == Detected('zh', chosen=True)
    assert bands == []


def test_chinese_that_is_not_chosen_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    _stand_in(monkeypatch, None)
    assert query_language('海边', ('es',)) == Detected('zh', chosen=False)


def test_mixed_scripts_go_to_the_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    bands = _stand_in(monkeypatch, 'zh')
    assert query_language('Anna在海边', FIVE) == Detected('zh', chosen=True)
    assert bands


def test_a_chosen_language_a_shipped_one_that_is_not_and_an_unsure_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stand_in(monkeypatch, 'es')
    assert query_language('la playa', ('es', 'fr')) == Detected('es', chosen=True)
    assert query_language('la playa', ('fr',)) == Detected('es', chosen=False)
    _stand_in(monkeypatch, None)
    assert query_language('la playa', FIVE) == Detected('en', chosen=True)
    _stand_in(monkeypatch, 'en')
    assert query_language('the beach', FIVE) == Detected('en', chosen=True)


@pytest.mark.parametrize(
    ('text', 'band'),
    [('playa', 1), ('la playa', 2), ('Ana en la playa', 3), ('a b c d e f', 3)],
)
def test_the_detector_is_chosen_by_the_number_of_words(
    monkeypatch: pytest.MonkeyPatch, text: str, band: int
) -> None:
    bands = _stand_in(monkeypatch, 'es')
    query_language(text, FIVE)
    assert bands == [band]


def test_every_band_has_a_minimum_distance() -> None:
    assert set(ql.MIN_DISTANCE) == {1, 2, 3}


# The confidence rule of one or two words: the detector says "unsure" (None) for most short foreign
# words; Lingua's confidence values (README 11.3) say how English the text is.


@pytest.mark.parametrize(
    ('confidences', 'expected'),
    [
        ({'es': 0.9, 'en': 0.05, 'pt': 0.05}, Detected('es', chosen=True)),
        ({'fr': 0.4, 'de': 0.3, 'en': 0.07, 'es': 0.23}, Detected('fr', chosen=True)),
        ({'de': 0.8, 'en': 0.15, 'fr': 0.05}, Detected('en', chosen=True)),
        ({'de': 0.95, 'en': 0.079, 'fr': 0.0}, Detected('de', chosen=True)),
        ({'de': 0.9, 'en': 0.081, 'fr': 0.0}, Detected('en', chosen=True)),
        ({'es': 0.45, 'en': 0.25, 'pt': 0.3}, Detected('en', chosen=True)),
        ({'en': 0.55, 'es': 0.45}, Detected('en', chosen=True)),
        ({'pt': 0.42, 'en': 0.12, 'es': 0.3, 'fr': 0.16}, Detected('en', chosen=True)),
    ],
)
def test_one_or_two_words_the_detector_doubts_go_by_how_english_they_are(
    monkeypatch: pytest.MonkeyPatch, confidences: dict[str, float], expected: Detected
) -> None:
    _stand_in(monkeypatch, None, confidences)
    assert query_language('playa', FIVE) == expected
    assert query_language('la playa', FIVE) == expected


def test_a_confident_foreign_answer_of_the_detector_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stand_in(monkeypatch, 'de', {'en': 1.0})
    assert query_language('Schnee', FIVE) == Detected('de', chosen=True)


def test_a_confident_english_answer_of_the_detector_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stand_in(monkeypatch, 'en', {'es': 0.95, 'en': 0.01, 'pt': 0.04})
    assert query_language('kite', FIVE) == Detected('en', chosen=True)


def test_three_words_never_use_the_confidence_values(monkeypatch: pytest.MonkeyPatch) -> None:
    _stand_in(monkeypatch, None, {'es': 0.95, 'en': 0.01, 'pt': 0.04})
    assert query_language('Ana en la playa', FIVE) == Detected('en', chosen=True)


# ------------------------------------------------------------------ Lingua itself


@pytest.fixture(scope='module')
def lingua() -> None:
    importlib.import_module('lingua')


def _wrong_for_english(words: list[str]) -> list[str]:
    return [w for w in words if query_language(w, FIVE) != Detected('en', chosen=True)]


@pytest.mark.parametrize('group', ['coco', 'meanings', 'searches', 'false_friends'])
def test_english_stays_english(lingua: None, group: str) -> None:
    assert _wrong_for_english(CASES['english_group'][group]) == []


@pytest.mark.parametrize('code', FIVE)
def test_short_foreign_words_are_found_at_least_as_often_as_recorded(
    lingua: None, code: str, capsys: pytest.CaptureFixture[str]
) -> None:
    words = CASES['short_words'][code]
    found = [w for w in words if query_language(w, FIVE) == Detected(code, chosen=True)]
    wrong = [w for w in words if query_language(w, FIVE).code not in (code, 'en')]
    with capsys.disabled():
        print(f'short {code}: {len(found)}/{len(words)} found, wrong language: {wrong}')
    assert len(found) / len(words) >= CASES['short_rate_floor'][code]
    if code == 'zh':
        assert wrong == []


@pytest.mark.parametrize('code', FIVE)
def test_short_foreign_words_are_sent_to_the_translator_at_least_as_often_as_recorded(
    lingua: None, code: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Any foreign answer sends the words on; the English words of the same sets stay English
    (``test_english_stays_english``)."""
    words = CASES['short_words'][code]
    sent = [w for w in words if query_language(w, FIVE).code != 'en']
    with capsys.disabled():
        print(f'short {code}: {len(sent)}/{len(words)} sent to the translator')
    assert len(sent) / len(words) >= CASES['short_sent_floor'][code]


def test_the_routing_table_of_short_queries(lingua: None) -> None:
    translate = [w for w in CASES['routing']['translate'] if query_language(w, FIVE).code == 'en']
    keep = [w for w in CASES['routing']['keep'] if query_language(w, FIVE).code != 'en']
    assert (translate, keep) == ([], [])


def test_phrases_of_three_to_six_words_are_found(lingua: None) -> None:
    latin = [(c, p) for c in ('es', 'fr', 'de', 'pt') for p in CASES['phrases'][c]]
    found = [p for c, p in latin if query_language(p, FIVE) == Detected(c, chosen=True)]
    assert len(found) >= 0.9 * len(latin)
    assert all(query_language(p, FIVE).code == 'zh' for p in CASES['phrases']['zh'])


def test_an_english_function_word_and_none_of_the_detected_language_is_english(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # w9 H016 "bench on Brandtow Strasse": a street name carried the vote to German, while "on" is English
    # and no German function word is in the text
    _stand_in(monkeypatch, 'de')
    assert query_language('bench on Brandtow Strasse', FIVE) == Detected('en', chosen=True)
    assert query_language('Bank an der Brandtow Strasse', FIVE) == Detected('de', chosen=True)
    # a word that is a function word of both (German "in") says nothing either way
    assert query_language('Bank in Brandtow Strasse', FIVE) == Detected('de', chosen=True)


def test_a_street_name_does_not_make_an_english_sentence_german(lingua: None) -> None:
    assert query_language('bench on Brandtow Strasse', FIVE) == Detected('en', chosen=True)

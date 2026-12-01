"""Which language a typed search is in (src/domain/query_language.py).

The rules (the Han rule, what is chosen, what is unsure) run against a stand-in detector. The groups that
need Lingua itself (English stays English, short foreign words, phrases) skip where it is not installed;
the API image pins ``lingua-language-detector``.
"""

from __future__ import annotations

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


def _stand_in(monkeypatch: pytest.MonkeyPatch, answer: str | None) -> list[int]:
    bands: list[int] = []

    def detector(band: int) -> Any:
        bands.append(band)
        found = (
            None
            if answer is None
            else SimpleNamespace(iso_code_639_1=SimpleNamespace(name=answer.upper()))
        )
        return SimpleNamespace(detect_language_of=lambda _text: found)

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


# ------------------------------------------------------------------ Lingua itself


@pytest.fixture(scope='module')
def lingua() -> None:
    pytest.importorskip('lingua')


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


def test_phrases_of_three_to_six_words_are_found(lingua: None) -> None:
    latin = [(c, p) for c in ('es', 'fr', 'de', 'pt') for p in CASES['phrases'][c]]
    found = [p for c, p in latin if query_language(p, FIVE) == Detected(c, chosen=True)]
    assert len(found) >= 0.9 * len(latin)
    assert all(query_language(p, FIVE).code == 'zh' for p in CASES['phrases']['zh'])

"""Which language a typed search is in: a Han-script rule, then Lingua over the shipped languages.

A text whose letters are all CJK ideographs is Chinese with no library call. Any other text goes to one
Lingua detector per word-count band (https://github.com/pemistahl/lingua-py, 2.2.0, thread-safe, most
accurate on short text); an unsure answer is English, the path a search took before this module
existed, so a doubt never sends words to a model. One or two words the detector is unsure of are
read again from Lingua's confidence values (README 11.3), because the minimum relative distance that
keeps one English word English leaves most short foreign words unsure. Called directly: it costs about
0.03 ms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Final

from src.domain.query_sentence_text import IDEOGRAPH, load_words, shipped_languages, split


if TYPE_CHECKING:
    from collections.abc import Iterable

    from lingua import LanguageDetector

ENGLISH: Final = 'en'
SHORT_WORDS: Final = 2
FOREIGN_ENGLISH_BELOW: Final = 0.08
"""A text of one or two words the detector is unsure of is foreign when Lingua's best language is not
English and English holds less than this share of the probability. A text the detector calls English stays
English, so a known English word never takes this road. The value was picked on a tune half and checked on
a held-out half (seeded split, ``scripts/research/multilingual/short_language_split.py``; tables in
``docs/research/multilingual_search_eval.md``): no English word of either half is called foreign, the nearest
being ``die`` at 0.089, and the foreign words sent on rise in every language. A rule that also took a text
the best language leads English by a wide margin added no word on either half and was dropped."""
MIN_DISTANCE: Final[dict[int, float]] = {1: 0.5, 2: 0.5, 3: 0.05}
"""The minimum relative distance of Lingua's two best languages, by the number of words of the text
(``3`` is three or more). One value cannot serve both ends: a high one keeps one English word
(``person``, ``kite``, ``bank``) English and finds too few phrases; a low one finds the phrases and calls
English words foreign (README: "do not set the minimum relative distance too high" for very short text).
With these values, 0 of 317 English words of one or two words are called foreign and 78 of 80 three- to
six-word phrases are found (``tests/domain/data/query_language_cases.json``, Lingua 2.2.0, 30 Nov 2026); the
short words it leaves unsure go on to the confidence rule above."""

_HAN: Final = re.compile(f'[{IDEOGRAPH}]')
_LETTER: Final = re.compile(r'[^\W\d_]')


@dataclass(frozen=True)
class Detected:
    """The language code of a text and whether the library's ``search_languages`` has it."""

    code: str
    chosen: bool


def _band(text: str) -> int:
    return min(max(len(split(text)), 1), 3)


@cache
def _detector(band: int) -> LanguageDetector:
    from lingua import IsoCode639_1, LanguageDetectorBuilder

    # PyO3 enums are not subscriptable; the README reads a member as an attribute (``IsoCode639_1.EN``).

    codes = [getattr(IsoCode639_1, c.upper()) for c in (ENGLISH, *shipped_languages())]
    return (
        LanguageDetectorBuilder.from_iso_codes_639_1(*codes)
        .with_minimum_relative_distance(MIN_DISTANCE[band])
        .with_preloaded_language_models()
        .build()
    )


def _by_confidence(detector: LanguageDetector, text: str) -> str | None:
    """The foreign language of a short ``text`` the detector was unsure of, or ``None`` when English may
    hold it. The values are sorted best first and sum to 1 (Lingua README 11.3)."""
    values = detector.compute_language_confidence_values(text)
    english = sum(v.value for v in values if v.language.iso_code_639_1.name.lower() == ENGLISH)
    code = values[0].language.iso_code_639_1.name.lower()
    return code if code != ENGLISH and english < FOREIGN_ENGLISH_BELOW else None


def _function_words_say_english(text: str, code: str) -> bool:
    """Whether ``text`` holds a function word of English (``on``, ``the``, ``with``) that ``code``'s words file
    does not list, and none of ``code``'s own. Function words are the most reliable sign of a short text's
    language (the stop-word profiles of language identification); a proper noun the library does not hold (a
    street, ``Brandtow Strasse``) is not, yet it can carry Lingua's vote. A word both files list (German
    ``in``) counts for neither. No caption of XM3600 in the five languages (16,488) meets this rule."""
    english, own = load_words(ENGLISH).function_words, load_words(code).function_words
    words = [t.word for t in split(text)]
    return any(w in english and w not in own for w in words) and not any(
        w in own and w not in english for w in words
    )


def _unsure() -> Detected:
    return Detected(ENGLISH, chosen=True)


def query_language(text: str, chosen: Iterable[str]) -> Detected:
    """The language of ``text``: ``Detected(code, chosen=True)`` for a language of ``chosen``,
    ``Detected(code, chosen=False)`` for a shipped language that is not, and English when the text has no
    letters, the detector is unsure, or nothing is chosen."""
    letters = _LETTER.findall(text)
    if not letters:
        return _unsure()
    allowed = set(chosen)
    if all(_HAN.fullmatch(c) for c in letters):
        return Detected('zh', chosen='zh' in allowed) if allowed else _unsure()
    if not allowed:
        return _unsure()
    band = _band(text)
    detector = _detector(band)
    found = detector.detect_language_of(text)
    code = None if found is None else found.iso_code_639_1.name.lower()
    if code is None and band <= SHORT_WORDS:
        code = _by_confidence(detector, text)
    if code is None or code == ENGLISH or _function_words_say_english(text, code):
        return _unsure()
    return Detected(code, chosen=code in allowed)


def _english_leads(text: str) -> bool:
    """Whether English is Lingua's best language of a short ``text`` (the values are sorted best first,
    README 11.3): the detector is sure of English, not merely not sure of another language."""
    values = _detector(_band(text)).compute_language_confidence_values(text)
    return values[0].language.iso_code_639_1.name.lower() == ENGLISH


def query_language_without_names(text: str, rest: str, chosen: Iterable[str]) -> Detected:
    """The language of ``text`` when the names the library holds (``text`` minus ``rest``) do not vote:
    ``rest`` is read in their place. One or two words are all Lingua can say little about (README: very short
    text), so a rest that long answers English only when English leads it (``shots of``); where the detector
    is merely unsure (``im Schnee``) the names do not make a foreign sentence English, and ``text`` is read
    whole."""
    found = query_language(rest, chosen)
    if found.code != ENGLISH or len(split(rest)) > SHORT_WORDS:
        return found
    if not set(chosen) or not _LETTER.search(rest) or _english_leads(rest):
        return found
    return query_language(text, chosen)


def warm_detector() -> None:
    """Load the detector models before the first search (the first call of Lingua builds them)."""
    for band in MIN_DISTANCE:
        _detector(band).detect_language_of('warm up')

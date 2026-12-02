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

from src.domain.query_sentence_text import IDEOGRAPH, shipped_languages, split


if TYPE_CHECKING:
    from collections.abc import Iterable

    from lingua import LanguageDetector

ENGLISH: Final = 'en'
SHORT_WORDS: Final = 2
FOREIGN_ENGLISH_BELOW: Final = 0.08
FOREIGN_LEAD: Final = 0.6
"""A text of one or two words the detector is unsure of is foreign when Lingua's best language is not
English and either English holds less than :data:`FOREIGN_ENGLISH_BELOW` of the probability or the best
language leads English by :data:`FOREIGN_LEAD`. A text the detector calls English stays English, so a
known English word never takes this road. ``tests/domain/data/query_language_cases.json`` (Lingua 2.2.0,
1 Dec 2026): of 317 English words of one or two words (COCO names, the meanings, photo searches, false
friends, 169 held-out common words) none is called foreign, the nearest being ``die`` at 0.09 English and
a lead of 0.50; the 223 foreign words of es, fr, de and pt go from 107 to 148 sent on."""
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
    best = values[0]
    code = best.language.iso_code_639_1.name.lower()
    if code == ENGLISH:
        return None
    if english < FOREIGN_ENGLISH_BELOW or best.value - english >= FOREIGN_LEAD:
        return code
    return None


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
    if code is None or code == ENGLISH:
        return _unsure()
    return Detected(code, chosen=code in allowed)


def warm_detector() -> None:
    """Load the detector models before the first search (the first call of Lingua builds them)."""
    for band in MIN_DISTANCE:
        _detector(band).detect_language_of('warm up')

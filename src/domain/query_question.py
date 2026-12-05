"""A question typed to the library search: what it asks for beyond what the sentence parser reads.

Pure functions, no database, no model. A question ("show me my favourite pictures of snow in Florence
with the text "open" written on it") is a sentence with more in it: favourites, a phrase read in the
picture (in quotes), videos, a colour of the photo, and street addresses the library does not hold. This
module finds those by the words of ``examples/understand/question_words/<language>.json`` and returns
them as chips of their own, plus the question without their words (the rest the sentence parser of
:mod:`src.domain.query_sentence` reads) and the words that must stay words (an either-or of a video and
something else, a street name). Every chip holds words of the question and a served filter term:
``favourite``, ``text`` (a quoted phrase, exact), ``media_kind``, ``colour``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.domain.query_sentence_text import WORDS_DIR, Token, fold, join_words, split, without_spans


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

QUESTION_WORDS_DIR: Final = WORDS_DIR / 'question_words'
QUOTED: Final = re.compile(r'["“„«]([^"“”„«»]{1,120})["”“»]')
"""A phrase in straight, curly or angle quotes: the person's own words read in the picture."""


@dataclass(frozen=True)
class QuestionWords:
    """One language's question words (folded), from its question words file."""

    favourite: frozenset[str]
    text_before: tuple[tuple[str, ...], ...]
    text_after: tuple[tuple[str, ...], ...]
    media: Mapping[str, str]
    only: frozenset[str]
    colours: Mapping[str, str]
    colour_after: frozenset[str]
    street_words: frozenset[str]
    ask_words: frozenset[str]


def _longest_first(seqs: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    return tuple(sorted((tuple(s) for s in seqs), key=len, reverse=True))


def load_question_words(language: str) -> QuestionWords | None:
    """The question words of ``language``; ``None`` when the language has no question words file."""
    path = QUESTION_WORDS_DIR / f'{language}.json'
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding='utf-8'))
    return QuestionWords(
        favourite=frozenset(raw['favourite']),
        text_before=_longest_first(raw['text_before']),
        text_after=_longest_first(raw['text_after']),
        media=raw['media'],
        only=frozenset(raw['only']),
        colours=raw['colours'],
        colour_after=frozenset(raw['colour_after']),
        street_words=frozenset(raw['street_words']),
        ask_words=frozenset(raw['ask_words']),
    )


@dataclass(frozen=True)
class QuestionChip:
    """One thing a question asks for that the sentence parser has no chip for: ``kind`` is ``favourite``,
    ``text``, ``media`` or ``colour``; ``terms`` are its ``LibraryFilter`` terms."""

    kind: str
    value: str
    typed: str
    terms: Mapping[str, Any]

    @property
    def chip_id(self) -> str:
        return f'{self.kind}:{self.value}'


@dataclass(frozen=True)
class Question:
    """The chips of the question, the question without their words (for the sentence parser) and the
    words cut out that stay words of the search (``kept``, as typed)."""

    chips: tuple[QuestionChip, ...]
    rest: str
    kept: tuple[str, ...]


def _ends_with(words: Sequence[str], at: int, seq: Sequence[str]) -> bool:
    return at - len(seq) >= 0 and tuple(words[at - len(seq) : at]) == tuple(seq)


def _starts_with(words: Sequence[str], at: int, seq: Sequence[str]) -> bool:
    return tuple(words[at : at + len(seq)]) == tuple(seq)


def _quoted(
    text: str, tokens: Sequence[Token], qw: QuestionWords
) -> list[tuple[int, int, QuestionChip]]:
    """A ``text`` chip for every quoted phrase, with the cue words before and after it (``the text``,
    ``written on it``)."""
    words = [t.word for t in tokens]
    out: list[tuple[int, int, QuestionChip]] = []
    for m in QUOTED.finditer(text):
        inside = [i for i, t in enumerate(tokens) if m.start(1) <= t.start and t.end <= m.end(1)]
        phrase = ' '.join(m.group(1).split())
        if not inside or not phrase:
            continue
        lo, hi = inside[0], inside[-1] + 1
        lo -= next((len(s) for s in qw.text_before if _ends_with(words, lo, s)), 0)
        hi += next((len(s) for s in qw.text_after if _starts_with(words, hi, s)), 0)
        terms = {'text': f'"{phrase}"'}
        out.append((lo, hi, QuestionChip('text', fold(phrase), phrase, terms)))
    return out


def _either_or(
    words: Sequence[str], at: int, qw: QuestionWords, any_words: frozenset[str]
) -> tuple[int, int] | None:
    """The span of ``only videos or only screenshots`` around the media word at ``at``: an any-of of a
    media kind and something else, which no filter holds; ``None`` when the word stands alone."""
    skip = qw.only
    j = at + 1
    while j < len(words) and words[j] in skip:
        j += 1
    if j < len(words) and words[j] in any_words:
        j += 1
        while j < len(words) and words[j] in skip:
            j += 1
        if j < len(words):
            lo = at
            while lo > 0 and words[lo - 1] in skip:
                lo -= 1
            return lo, j + 1
    i = at - 1
    while i >= 0 and words[i] in skip:
        i -= 1
    if i >= 0 and words[i] in any_words:
        i -= 1
        while i >= 0 and words[i] in skip:
            i -= 1
        if i >= 0:
            return i, at + 1
    return None


def _streets(tokens: Sequence[Token], qw: QuestionWords) -> list[tuple[int, int]]:
    """The spans of street addresses (``Hallowby Street``, ``Lark Hill Road``): capitalised words that end in a
    capitalised street word, never the question's first word. The library holds towns, not streets."""
    out: list[tuple[int, int]] = []
    for i, t in enumerate(tokens):
        if t.word not in qw.street_words or not t.typed[:1].isupper() or i < 2:
            continue
        lo = i
        while lo - 1 >= 1 and tokens[lo - 1].typed[:1].isupper():
            lo -= 1
        if lo < i:
            out.append((lo, i + 1))
    return out


def read_question(text: str, qw: QuestionWords, any_words: frozenset[str]) -> Question:
    """The chips ``text`` asks for beyond the sentence parser's, the rest for the parser and the words kept.

    ``any_words`` are the ``or`` words of the sentence's words file. A word is in at most one span: quoted
    phrases first, then street addresses, either-ors, videos, colours and favourites."""
    tokens = split(text)
    words = [t.word for t in tokens]
    taken = [False] * len(words)
    spans: list[tuple[int, int]] = []
    kept: list[tuple[int, int]] = []
    chips: list[tuple[int, QuestionChip]] = []

    def free(lo: int, hi: int) -> bool:
        return not any(taken[lo:hi])

    def take(lo: int, hi: int) -> None:
        taken[lo:hi] = [True] * (hi - lo)
        spans.append((lo, hi))

    for lo, hi, chip in _quoted(text, tokens, qw):
        if free(lo, hi):
            take(lo, hi)
            chips.append((lo, chip))
    for lo, hi in _streets(tokens, qw):
        if free(lo, hi):
            take(lo, hi)
            kept.append((lo, hi))
    favourite: list[int] = []
    for i, w in enumerate(words):
        if taken[i]:
            continue
        if w in qw.media:
            either = _either_or(words, i, qw, any_words)
            if either is not None:
                if free(*either):
                    take(*either)
                    kept.append(either)
                continue
            take(i, i + 1)
            kind = qw.media[w]
            chips.append((i, QuestionChip('media', kind, tokens[i].typed, {'media_kind': kind})))
        elif w in qw.colours and i + 1 < len(words) and words[i + 1] in qw.colour_after:
            take(i, i + 1)
            name = qw.colours[w]
            chips.append((i, QuestionChip('colour', name, tokens[i].typed, {'colour': [name]})))
        elif w in qw.favourite:
            take(i, i + 1)
            favourite.append(i)
    if favourite:
        said = join_words(tokens[i].typed for i in favourite)
        chips.append((favourite[0], QuestionChip('favourite', 'true', said, {'favourite': True})))
    shown = [
        tokens[i].typed
        for lo, hi in sorted(kept)
        for i in range(lo, hi)
        if words[i] not in qw.only and words[i] not in any_words
    ]
    merged = _one_per_value(chips)
    return Question(merged, without_spans(text, tokens, spans), tuple(shown))


def _one_per_value(chips: Sequence[tuple[int, QuestionChip]]) -> tuple[QuestionChip, ...]:
    """The chips in question order, one per id (``blue photos ... blue pictures`` is one chip)."""
    seen: dict[str, QuestionChip] = {}
    for _at, chip in sorted(chips, key=lambda c: c[0]):
        seen.setdefault(chip.chip_id, chip)
    return tuple(seen.values())


def without_ask_words(words: Sequence[str], qw: QuestionWords, little: frozenset[str]) -> list[str]:
    """``words`` (as typed) without the words that only frame a question (``can you show me``) and the
    little words: what is left is what the question is about."""
    return [w for w in words if fold(w) not in qw.ask_words and fold(w) not in little]


__all__ = [
    'QUESTION_WORDS_DIR',
    'Question',
    'QuestionChip',
    'QuestionWords',
    'load_question_words',
    'read_question',
    'without_ask_words',
]

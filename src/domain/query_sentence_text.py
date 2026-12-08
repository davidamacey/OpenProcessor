"""The words of a typed sentence: the language file, folding, tokens, candidate runs, and the vocabulary
types the parser reads (:mod:`src.domain.query_sentence` is the entry point)."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Callable, Iterable, Mapping, Sequence

MAX_RUN: Final = 4
MAX_WORDS: Final = 60
WORDS_DIR: Final = Path(__file__).resolve().parents[2] / 'examples' / 'understand'
IDEOGRAPH: Final = '\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff'
"""The CJK ideographs. There is no word boundary inside a run of them without a dictionary (Unicode
UAX #29), so each is a word of its own, as Lucene's ``StandardTokenizer`` does; the library's names are
the dictionary (a candidate run of 1 to 4 ideographs)."""
WORD = re.compile(rf"[{IDEOGRAPH}]|(?:(?![{IDEOGRAPH}])[^\W_]|[\u0300-\u036f])+(?:['\u2019]s\b)?")
PIECE = re.compile(rf'[{IDEOGRAPH}]|(?:(?![{IDEOGRAPH}])[^\W_])+')
_IDEOGRAPH_END = re.compile(rf'[{IDEOGRAPH}]$')
_IDEOGRAPH_START = re.compile(rf'^[{IDEOGRAPH}]')


class WordsError(ValueError):
    """The language file of the sentence does not exist."""


@dataclass(frozen=True)
class Words:
    """One language's words: the little words, the month and season names, the date phrases, the
    short forms of camera makes (``examples/understand/<language>.json``)."""

    language: str
    dateparser_language: str
    english_name: str
    little: frozenset[str]
    any_words: frozenset[str]
    none_words: frozenset[str]
    months: Mapping[str, int]
    month_needs_cue: frozenset[str]
    month_cue: frozenset[str]
    seasons: Mapping[str, str]
    dates: Mapping[str, Any]
    make_forms: Mapping[str, str]
    model_stop: frozenset[str]
    camera_needs_cue: frozenset[str]
    camera_cue_before: tuple[tuple[str, ...], ...]
    camera_make_cue_after: tuple[tuple[str, ...], ...]
    plural_suffixes: tuple[str, ...]

    @property
    def function_words(self) -> frozenset[str]:
        """The words that only join or introduce the others (``at``, ``the``, ``or``, ``not``): the language
        file's little, any and none words. A single one of them is never a chip, whatever a keyword or an
        album of the library is called."""
        return self.little | self.any_words | self.none_words


@lru_cache(maxsize=8)
def load_words(language: str) -> Words:
    """The words file of ``language``; raises :class:`WordsError` when there is none."""
    path = WORDS_DIR / f'{language}.json'
    if not path.is_file():
        msg = f'no sentence words file for the language {language!r}'
        raise WordsError(msg)
    raw = json.loads(path.read_text(encoding='utf-8'))
    return Words(
        language=raw['language'],
        dateparser_language=raw['dateparser_language'],
        english_name=raw['english_name'],
        little=frozenset(raw['little_words']),
        any_words=frozenset(raw['any_words']),
        none_words=frozenset(raw['none_words']),
        months=raw['months'],
        month_needs_cue=frozenset(raw['month_needs_cue']),
        month_cue=frozenset(raw['month_cue_words']),
        seasons=raw['seasons'],
        dates=raw['dates'],
        make_forms=raw['camera_make_forms'],
        model_stop=frozenset(raw['camera_model_stop']),
        camera_needs_cue=frozenset(raw['camera_needs_cue']),
        camera_cue_before=tuple(tuple(p) for p in raw['camera_cue_before']),
        camera_make_cue_after=tuple(tuple(p) for p in raw['camera_make_cue_after']),
        plural_suffixes=tuple(raw['plural_suffixes']),
    )


@dataclass(frozen=True)
class Context:
    """What the library says about itself: its day, its hemisphere, the first year a photo can
    carry, and the words of its language."""

    today: dt.date
    words: Words
    southern: bool = False
    first_year: int = 1900


# ------------------------------------------------------------------ words


def fold(text: str) -> str:
    """Case and accents folded; a trailing possessive ``'s`` dropped."""
    text = text.replace('\u2019', "'")
    text = re.sub(r"(?<=\w)'s\b", '', text)
    decomposed = unicodedata.normalize('NFKD', text.casefold())
    return ''.join(c for c in decomposed if not unicodedata.combining(c))


@dataclass(frozen=True)
class Token:
    """A folded word and the word as typed (``at`` is its place among the typed words; ``start`` and ``end``
    are the offsets of the typed word in the text)."""

    word: str
    typed: str
    at: int
    start: int
    end: int


def split(text: str) -> list[Token]:
    """The folded words of ``text`` (letters and digits of any script), each with its typed form."""
    out: list[Token] = []
    for at, m in enumerate(WORD.finditer(text)):
        out.extend(
            Token(w, m.group(), at, m.start(), m.end()) for w in PIECE.findall(fold(m.group()))
        )
    return out


def _is_punctuation(char: str) -> bool:
    return unicodedata.category(char).startswith('P')


def _is_opening(char: str) -> bool:
    return unicodedata.category(char) in ('Ps', 'Pi')


def _trim(text: str, drop: Callable[[str], bool], *, front: bool) -> str:
    """``text`` without the whitespace and the characters ``drop`` accepts at its front or its end."""
    chars = list(text)
    while chars and (chars[0 if front else -1].isspace() or drop(chars[0 if front else -1])):
        chars.pop(0 if front else -1)
    return ''.join(chars)


def without_spans(text: str, tokens: Sequence[Token], spans: Iterable[tuple[int, int]]) -> str:
    """``text`` as typed (punctuation kept) without the words of the token ``spans``.

    Where a span was cut, the punctuation that followed it goes too (``Paris, and ate`` gives ``and ate``),
    an opening bracket or quote before it goes, and so does the punctuation before it when nothing is left
    after it. Punctuation between two words that stay is kept. Whitespace is collapsed and trimmed."""
    cuts = sorted(
        (tokens[lo].start, tokens[hi - 1].end) for lo, hi in spans if 0 <= lo < hi <= len(tokens)
    )
    out = ''
    position = 0
    cut_before = False
    dangling = False
    for start, end in (*cuts, (len(text), len(text))):
        segment = text[position : max(position, start)]
        position = max(position, end)
        if cut_before:
            segment = _trim(segment, _is_punctuation, front=True)
        if segment.strip():
            if cut_before:
                out = _trim(out, _is_opening, front=False)
            # the words on both sides of a cut stay apart (no space between two ideographs)
            out = join_words([out, segment]) if out else segment
            dangling = False
        elif cut_before:
            dangling = True
        cut_before = True
    if dangling:
        out = _trim(out, _is_punctuation, front=False)
    return ' '.join(out.split())


def join_words(pieces: Iterable[str]) -> str:
    """``pieces`` joined with a space, except between two ideographs (a name such as ``安娜`` is one
    string in the library)."""
    out = ''
    for piece in pieces:
        if out and not (_IDEOGRAPH_END.search(out) and _IDEOGRAPH_START.match(piece)):
            out += ' '
        out += piece
    return out


def folded(text: str) -> str:
    """``text`` as the vocabulary names are folded: its words, folded, one space apart (ideographs
    run together)."""
    return join_words(PIECE.findall(fold(text)))


def typed(tokens: Sequence[Token]) -> str:
    return join_words(t.typed for _, t in first_of_word(tokens))


def without_little_words(text: str, words: Words) -> str:
    """``text`` as typed minus its bare little words (``at``, ``the``), as the words left beside chips
    lose theirs. A sentence with a quote keeps every word (a phrase is the person's own search syntax),
    and one made of little words alone stays whole."""
    if '"' in text:
        return text.strip()
    kept = [w for w in text.split() if w.casefold() not in words.little]
    return ' '.join(kept) or text.strip()


def shipped_languages() -> tuple[str, ...]:
    """The codes of the words files other than English, sorted: the languages a search understands
    besides English."""
    return tuple(sorted(p.stem for p in WORDS_DIR.glob('*.json') if p.stem != 'en'))


def first_of_word(tokens: Sequence[Token]) -> Iterable[tuple[int, Token]]:
    last = -1
    for i, t in enumerate(tokens):
        if t.at != last:
            yield i, t
        last = t.at


def candidates(words: Sequence[str]) -> list[tuple[int, int]]:
    """Every run of 1 to 4 words of the first 60 words, longest first, then left to right."""
    n = min(len(words), MAX_WORDS)
    return [(i, i + k) for k in range(MAX_RUN, 0, -1) for i in range(n - k + 1)]


def singular(run: tuple[str, ...], suffixes: Sequence[str]) -> list[tuple[str, ...]]:
    """The run itself and the run with a plural ending taken off its last word."""
    out = [run]
    last = run[-1]
    out.extend(
        (*run[:-1], last[: -len(suffix)])
        for suffix in suffixes
        if last.endswith(suffix) and len(last) > len(suffix) + 1
    )
    return out


def candidate_names(text: str, words: Words) -> list[str]:
    """The folded strings of every run of the sentence and their singular forms: what one read of
    each vocabulary kind is asked for, in one list."""
    folded = [t.word for t in split(text)]
    names: dict[str, None] = {}
    for s, e in candidates(folded):
        for variant in singular(tuple(folded[s:e]), words.plural_suffixes):
            names[join_words(variant)] = None
    return list(names)


_ID_PREFIX: Final = {'camera_make': 'camera-make', 'camera_model': 'camera'}


@dataclass(frozen=True)
class Reading:
    """One thing a run of words can mean. ``terms`` are the filter terms it adds (the names of
    ``LibraryFilter``); a date holds its span in ``value`` (``2019-01-01..2019-12-31``)."""

    kind: str
    value: str
    label: str = ''
    photos: int = 0
    terms: Mapping[str, Any] = field(default_factory=dict)
    weak: bool = False
    """A reading that is only a guess: an everyday word (``apple``) read as a camera with no camera
    cue beside it. It ranks after every other reading of its span and builds no chip alone."""

    @property
    def chip_kind(self) -> str:
        return 'camera' if self.kind.startswith('camera') else self.kind

    @property
    def chip_id(self) -> str:
        return f'{_ID_PREFIX.get(self.kind, self.kind)}:{self.value}'


@dataclass(frozen=True)
class Vocabulary:
    """What the library holds. ``names`` maps a kind (``person``, ``place``, ``album``, ``keyword``,
    ``class``) to its folded names and their readings; ``cameras`` are the library's
    (make, model) pairs as stored, ``camera_photos`` the photos in view of the ones the sentence names;
    ``meaning_named`` answers a folded text with the meaning it names."""

    names: Mapping[str, Mapping[str, Sequence[Reading]]] = field(default_factory=dict)
    cameras: Sequence[tuple[str, str]] = ()
    meaning_named: Callable[[str], Reading | None] = lambda _text: None
    camera_photos: Mapping[tuple[str, str], int] = field(default_factory=dict)
    """The photos in view of the (make, model) pairs the sentence names: the tie of two makes one run
    answers to (``Nikon`` and ``NIKON CORPORATION``) goes to the one with more, as for every other kind."""

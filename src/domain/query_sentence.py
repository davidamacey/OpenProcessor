"""One typed sentence into chips and leftover words: the rules of the understood search.

Pure functions, no database, no model (chapter 10 INTERFACE section 3; the rules run RQ1 measured,
``docs/research/sentence_parser_eval.md``). The caller reads the library's vocabulary (people, places,
albums, keywords, classes, cameras) and passes it in as a :class:`Vocabulary`; this module folds the
sentence, finds every run of one to four words longest first, reads the dates by its own rules
(year, month, season, relative phrases against the library's day) and by ``dateparser`` for the
phrases they do not cover, claims each word once (kind order on a tie), joins ``or`` and
``not``/``without`` into one chip, and returns the chips and the words no chip took. Every word is in
a chip or in the leftover words (the little words of the language file are the one exception).
"""

from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import itertools
import json
import re
import unicodedata
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

MAX_RUN: Final = 4
MAX_WORDS: Final = 60
WORDS_DIR: Final = Path(__file__).resolve().parents[2] / 'examples' / 'understand'
KIND_ORDER: Final = ('date', 'person', 'place', 'camera', 'album', 'keyword', 'class', 'meaning')
SEASON_MONTHS: Final = {
    'north': {'winter': (12, 2), 'spring': (3, 5), 'summer': (6, 8), 'autumn': (9, 11)},
    'south': {'summer': (12, 2), 'autumn': (3, 5), 'winter': (6, 8), 'spring': (9, 11)},
}
_WORD = re.compile(r"(?:[^\W_]|[\u0300-\u036f])+(?:['\u2019]s\b)?")
_PIECE = re.compile(r'[^\W_]+')


class WordsError(ValueError):
    """The language file of the sentence does not exist."""


@dataclass(frozen=True)
class Words:
    """One language's words: the little words, the month and season names, the date phrases, the
    short forms of camera makes (``examples/understand/<language>.json``)."""

    language: str
    dateparser_language: str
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
    plural_suffixes: tuple[str, ...]
    southern_countries: frozenset[str]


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
        plural_suffixes=tuple(raw['plural_suffixes']),
        southern_countries=frozenset(raw['southern_hemisphere_countries']),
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
    """A folded word and the word as typed (``at`` is its place among the typed words)."""

    word: str
    typed: str
    at: int


def split(text: str) -> list[Token]:
    """The folded words of ``text`` (letters and digits of any script), each with its typed form."""
    out: list[Token] = []
    for at, m in enumerate(_WORD.finditer(text)):
        out.extend(Token(w, m.group(), at) for w in _PIECE.findall(fold(m.group())))
    return out


def folded(text: str) -> str:
    """``text`` as the vocabulary names are folded: its words, folded, one space apart."""
    return ' '.join(_PIECE.findall(fold(text)))


def _typed(tokens: Sequence[Token]) -> str:
    return ' '.join(t.typed for _, t in _first_of_word(tokens))


def _first_of_word(tokens: Sequence[Token]) -> Iterable[tuple[int, Token]]:
    last = -1
    for i, t in enumerate(tokens):
        if t.at != last:
            yield i, t
        last = t.at


def candidates(words: Sequence[str]) -> list[tuple[int, int]]:
    """Every run of 1 to 4 words of the first 60 words, longest first, then left to right."""
    n = min(len(words), MAX_WORDS)
    return [(i, i + k) for k in range(MAX_RUN, 0, -1) for i in range(n - k + 1)]


def _singular(run: tuple[str, ...], suffixes: Sequence[str]) -> list[tuple[str, ...]]:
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
        for variant in _singular(tuple(folded[s:e]), words.plural_suffixes):
            names[' '.join(variant)] = None
    return list(names)


# ------------------------------------------------------------- vocabulary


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
    (make, model) pairs as stored; ``meaning_named`` answers a folded text with the meaning it names."""

    names: Mapping[str, Mapping[str, Sequence[Reading]]] = field(default_factory=dict)
    cameras: Sequence[tuple[str, str]] = ()
    meaning_named: Callable[[str], Reading | None] = lambda _text: None


@dataclass(frozen=True)
class CameraIndex:
    """The cameras as the words people type for them: makes and short forms, model prefixes."""

    makes: Mapping[tuple[str, ...], frozenset[str]]
    prefixes: Mapping[tuple[str, ...], frozenset[tuple[str, str]]]
    models_of: Mapping[str, frozenset[str]]
    shown: Mapping[str, str]


def camera_index(pairs: Sequence[tuple[str, str]], words: Words) -> CameraIndex:
    """Index the pairs: a make by its words, its first word and the short forms of the language
    file; a model by every prefix of its words and of its words without the make's first word."""
    makes: dict[tuple[str, ...], set[str]] = {}
    prefixes: dict[tuple[str, ...], set[tuple[str, str]]] = {}
    models_of: dict[str, set[str]] = {}
    shown: dict[str, str] = {}
    for make, model in sorted(set(pairs)):
        key = ' '.join(_PIECE.findall(fold(make)))
        mtoks = tuple(key.split())
        if key:  # a camera that wrote no make has a model only
            shown.setdefault(key, make)
            models_of.setdefault(key, set()).add(model)
            forms = {mtoks, mtoks[:1]}
            for form, target in words.make_forms.items():
                if tuple(_PIECE.findall(fold(target))) in (mtoks, mtoks[:1]):
                    forms.add(tuple(_PIECE.findall(fold(form))))
            for spelled in forms:
                makes.setdefault(spelled, set()).add(key)
        toks = tuple(_PIECE.findall(fold(model)))
        spoken = [toks, *([toks[1:]] if len(toks) > 1 and toks[:1] == mtoks[:1] else [])]
        for f in spoken:
            for k in range(1, len(f) + 1):
                prefixes.setdefault(f[:k], set()).add((make, model))
    return CameraIndex(
        {k: frozenset(v) for k, v in makes.items()},
        {k: frozenset(v) for k, v in prefixes.items()},
        {k: frozenset(v) for k, v in models_of.items()},
        shown,
    )


def _camera_run_ok(run: tuple[str, ...], words: Words) -> bool:
    """A single word is a camera model only from three letters and when it is no loose word of
    the language file (``pro``, ``max``, ``mark``)."""
    return len(run) > 1 or (len(run[0]) >= 3 and run[0] not in words.model_stop)


def _camera_readings(run: tuple[str, ...], cams: CameraIndex, words: Words) -> list[Reading]:
    if run in cams.makes:
        return [
            Reading(
                'camera_make',
                key,
                cams.shown[key],
                terms={'camera_model': sorted(cams.models_of[key])},
            )
            for key in sorted(cams.makes[run])
        ]
    if run in cams.prefixes and _camera_run_ok(run, words):
        models = sorted({model for _make, model in cams.prefixes[run]})
        return [
            Reading(
                'camera_model',
                ' '.join(run),
                _shown_run(run, models[0]),
                terms={'camera_model': models},
            )
        ]
    return []


def _shown_run(run: tuple[str, ...], model: str) -> str:
    """The run as the library writes the model: its first words, or the words after the make."""
    written = _WORD.findall(model)
    folded = [w for w in (_PIECE.findall(fold(x)) for x in written) if w]
    skip = 0 if tuple(w[0] for w in folded[: len(run)]) == run else 1
    return ' '.join(written[skip : skip + len(run)])


def matched_cameras(text: str, vocab: Vocabulary, ctx: Context) -> list[tuple[str, str]]:
    """The (make, model) pairs any run of the sentence names: the ones the caller checks for a photo
    in view before they may become a chip."""
    cams = camera_index(vocab.cameras, ctx.words)
    folded = [t.word for t in split(text)]
    pairs: set[tuple[str, str]] = set()
    for s, e in candidates(folded):
        run = tuple(folded[s:e])
        for key in cams.makes.get(run, ()):
            pairs.update((m, model) for m, model in vocab.cameras if _key(m) == key)
        pairs.update(cams.prefixes.get(run, ()))
    return sorted(pairs)


def _key(make: str) -> str:
    return ' '.join(_PIECE.findall(fold(make)))


def _readings(
    run: tuple[str, ...], vocab: Vocabulary, cams: CameraIndex, words: Words
) -> list[Reading]:
    """Every reading of one run apart from dates; the singular form counts for keywords, classes
    and meanings only."""
    out: list[Reading] = []
    text = ' '.join(run)
    for kind in ('person', 'place'):
        out += vocab.names.get(kind, {}).get(text, [])
    out += _camera_readings(run, cams, words)
    out += vocab.names.get('album', {}).get(text, [])
    for kind in ('keyword', 'class', 'meaning'):
        for variant in _singular(run, words.plural_suffixes):
            joined = ' '.join(variant)
            if kind == 'meaning':
                meaning = vocab.meaning_named(joined)
                hits = [meaning] if meaning else []
            else:
                hits = list(vocab.names.get(kind, {}).get(joined, []))
            if hits:
                out += hits[:1]
                break
    return out


# ------------------------------------------------------------------ dates


def _span(a: dt.date, b: dt.date, label: str = '') -> Reading:
    iso = f'{a.isoformat()}..{b.isoformat()}'
    return Reading(
        'date', iso, label, terms={'taken_from': a.isoformat(), 'taken_to': b.isoformat()}
    )


def date_of(reading: Reading) -> tuple[dt.date, dt.date]:
    """The span of a date reading."""
    a, b = reading.value.split('..')
    return dt.date.fromisoformat(a), dt.date.fromisoformat(b)


def _month_span(year: int, month: int) -> tuple[dt.date, dt.date]:
    return dt.date(year, month, 1), dt.date(year, month, calendar.monthrange(year, month)[1])


def _season_span(months: tuple[int, int], year: int) -> tuple[dt.date, dt.date]:
    """The season that starts in ``year`` (one that starts in December ends in the next year)."""
    start, end = months
    return dt.date(year, start, 1), _month_span(year + 1 if end < start else year, end)[1]


def _latest_season(
    months: tuple[int, int], today: dt.date, *, ended: bool
) -> tuple[dt.date, dt.date]:
    for year in range(today.year, today.year - 3, -1):
        s, e = _season_span(months, year)
        if (e < today) if ended else (s <= today):
            return s, e
    raise ValueError(months)


def _week_of(day: dt.date) -> tuple[dt.date, dt.date]:
    monday = day - dt.timedelta(days=day.weekday())
    return monday, monday + dt.timedelta(days=6)


def _back(unit: str, count: int, today: dt.date) -> tuple[dt.date, dt.date]:
    """The day, the Monday-to-Sunday week, the calendar month or the calendar year that lies
    ``count`` of ``unit`` before ``today``."""
    if unit == 'day':
        day = today - dt.timedelta(days=count)
        return day, day
    if unit == 'week':
        return _week_of(today - dt.timedelta(days=7 * count))
    if unit == 'month':
        idx = today.year * 12 + today.month - 1 - count
        return _month_span(idx // 12, idx % 12 + 1)
    return dt.date(today.year - count, 1, 1), dt.date(today.year - count, 12, 31)


def _past_year(month: int, today: dt.date) -> int:
    """The year of the latest ``month`` that has started on or before ``today``."""
    return today.year if month <= today.month else today.year - 1


def _one(year: int, month: int, day: int) -> tuple[dt.date, dt.date]:
    try:
        d = dt.date(year, month, day)
    except ValueError:
        d = _month_span(year, month)[0]
    return d, d


def _at(w: Sequence[str], k: int) -> str:
    return w[k] if 0 <= k < len(w) else ''


def _is_year(word: str, ctx: Context) -> bool:
    return len(word) == 4 and word.isdigit() and ctx.first_year <= int(word) <= ctx.today.year


def _ordinal_day(word: str) -> int | None:
    m = re.fullmatch(r'(\d{1,2})(st|nd|rd|th)?', word)
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 31 else None


Hit = tuple[int, dt.date, dt.date]  # (end index, from, to)


def _day_month(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    """``5 june 2018`` and ``5 june``."""
    day = _ordinal_day(w[i])
    if day is None or len(w[i]) == 4 or _at(w, i + 1) not in ctx.words.months:
        return None
    month = ctx.words.months[w[i + 1]]
    if _is_year(_at(w, i + 2), ctx):
        return i + 3, *_one(int(w[i + 2]), month, day)
    return i + 2, *_one(_past_year(month, ctx.today), month, day)


def _month(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    """``june 5th 2018``, ``june 2018`` and ``june``; a month that is also a verb needs a year, a
    day or the cue word before it."""
    a, nxt = w[i], _at(w, i + 1)
    if a not in ctx.words.months:
        return None
    if a in ctx.words.month_needs_cue and not (
        _is_year(nxt, ctx) or _ordinal_day(nxt) is not None or _at(w, i - 1) in ctx.words.month_cue
    ):
        return None
    month = ctx.words.months[a]
    d2 = _ordinal_day(nxt)
    if d2 is not None and not _is_year(nxt, ctx) and _is_year(_at(w, i + 2), ctx):
        return i + 3, *_one(int(w[i + 2]), month, d2)
    if _is_year(nxt, ctx):
        return i + 2, *_month_span(int(nxt), month)
    return i + 1, *_month_span(_past_year(month, ctx.today), month)


def _season(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    """``summer 2019``, ``last summer`` and ``this summer``."""
    table = SEASON_MONTHS['south' if ctx.southern else 'north']
    d = ctx.words.dates
    a, nxt = w[i], _at(w, i + 1)
    if a in ctx.words.seasons and _is_year(nxt, ctx):
        return i + 2, *_season_span(table[ctx.words.seasons[a]], int(nxt))
    if a in (d['last'], d['this']) and nxt in ctx.words.seasons:
        months = table[ctx.words.seasons[nxt]]
        return i + 2, *_latest_season(months, ctx.today, ended=(a == d['last']))
    return None


def _last_period(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    """``last week``, ``last weekend``, ``last month``, ``last year`` and ``yesterday``."""
    today, d = ctx.today, ctx.words.dates
    if w[i] == d['yesterday']:
        return i + 1, today - dt.timedelta(days=1), today - dt.timedelta(days=1)
    if w[i] != d['last']:
        return None
    unit = d['units'].get(_at(w, i + 1))
    if unit in ('week', 'month', 'year'):
        return i + 2, *_back(unit, 1, today)
    if unit == 'weekend':
        sat = today - dt.timedelta(days=(today.weekday() - 5) % 7 or 7)
        return i + 2, sat, sat + dt.timedelta(days=1)
    return None


def _count(word: str, ctx: Context) -> int | None:
    if word.isdigit() and len(word) <= 2:
        return int(word)
    number: int | None = ctx.words.dates['numbers'].get(word)
    return number


def _ago(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    """``3 weeks ago``: a day for days, the Monday-to-Sunday week, the calendar month or year."""
    d = ctx.words.dates
    count, unit = _count(w[i], ctx), d['units'].get(_at(w, i + 1))
    if count is None or unit not in ('day', 'week', 'month', 'year') or _at(w, i + 2) != d['ago']:
        return None
    return i + 3, *_back(unit, count, ctx.today)


def _year(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    if _is_year(w[i], ctx):
        return i + 1, dt.date(int(w[i]), 1, 1), dt.date(int(w[i]), 12, 31)
    return None


_DATE_RULES = (_day_month, _month, _season, _last_period, _ago, _year)


def dates_in(words: Sequence[str], ctx: Context) -> list[tuple[int, int, Reading]]:
    """The date phrases our own rules read, as (start, end, reading), left to right."""
    found: list[tuple[int, int, Reading]] = []
    i = 0
    while i < len(words):
        hit = next((h for rule in _DATE_RULES if (h := rule(words, i, ctx))), None)
        if hit:
            found.append((i, hit[0], _span(hit[1], hit[2])))
            i = hit[0]
        else:
            i += 1
    return found


# ------------------------------------------------------ dateparser: the rest


def accept_phrase(phrase: str, words: Words) -> bool:
    """The confidence rule for a phrase ``dateparser`` finds beyond our own rules: at least four
    letters or digits, a digit, a month name or a relative word in it (a bare weekday, ``now`` or
    ``may`` is not enough), and no time of day."""
    p = phrase.casefold()
    d = words.dates
    clock = '|'.join(map(re.escape, d['time_of_day']))
    suffix = '|'.join(map(re.escape, d['time_suffixes']))
    if len(re.sub(r'\W', '', p)) < 4 or re.search(rf'\d\s*({suffix})\b|\d:\d|\b({clock})\b', p):
        return False
    cues = '|'.join(map(re.escape, d['relative_cues']))
    return bool(
        re.search(r'\d', p)
        or any(m in p.split() for m in words.months)
        or re.search(rf'\b({cues})\b', p)
    )


def _period_span(day: dt.date, period: str) -> tuple[dt.date, dt.date]:
    if period == 'week':
        return _week_of(day)
    if period == 'month':
        return _month_span(day.year, day.month)
    if period == 'year':
        return dt.date(day.year, 1, 1), dt.date(day.year, 12, 31)
    return day, day


def dateparser_dates(text: str, ctx: Context) -> list[tuple[str, dt.date, dt.date]]:
    """The date phrases of ``text`` by ``dateparser.search.search_dates`` (the language of the
    words file, never detected; the library's day as the base; past dates preferred), each with the
    span of its period as ``DateDataParser`` reports it. CPU work: callers keep it off the event loop."""
    import dateparser.search
    from dateparser.date import DateDataParser

    language = [ctx.words.dateparser_language]
    settings = {
        'RELATIVE_BASE': dt.datetime.combine(ctx.today, dt.time(12, 0)),
        'PREFER_DATES_FROM': 'past',
    }
    found = dateparser.search.search_dates(text, languages=language, settings=settings)
    ddp = DateDataParser(languages=language, settings=settings)
    out: list[tuple[str, dt.date, dt.date]] = []
    for phrase, when in found or []:
        data = ddp.get_date_data(phrase)
        a, b = _period_span(when.date(), data['period'] if data['date_obj'] else 'day')
        out.append((phrase, a, b))
    return out


def warm_dates() -> None:
    """Make the first real sentence as fast as the rest (the import and the rules compile on the
    first call of ``dateparser``)."""
    dateparser_dates('yesterday', Context(dt.date(2000, 1, 1), load_words('en')))


def _phrase_dates(
    text: str, tokens: Sequence[Token], ctx: Context, own: Sequence[tuple[int, int, Reading]]
) -> list[tuple[int, int, Reading]]:
    """The phrases ``dateparser`` adds: confident ones that no own rule covers, trimmed of little
    words, never a span that starts after the library's day."""
    words = [t.word for t in tokens]
    little = ctx.words.little | {'the'}
    out: list[tuple[int, int, Reading]] = []
    for phrase, a, b in dateparser_dates(fold(text), ctx):
        if not accept_phrase(phrase, ctx.words) or a > ctx.today:
            continue
        ph = _PIECE.findall(fold(phrase))
        while ph and ph[0] in little:
            ph.pop(0)
        while ph and ph[-1] in little:
            ph.pop()
        for i in range(len(words) - len(ph) + 1) if ph else ():
            end = i + len(ph)
            if words[i:end] == ph and not any(i < e and s < end for s, e, _ in (*own, *out)):
                out.append((i, end, _span(a, b)))
                break
    return out


# -------------------------------------------------------------- assembly


@dataclass(frozen=True)
class Found:
    """A span of the sentence one chip took: the reading kept, and the other readings it could
    have been (kind order, then more photos)."""

    start: int
    end: int
    reading: Reading
    alternatives: tuple[Reading, ...] = ()
    folded: tuple[tuple[int, int], ...] = ()
    """The spans of the second date or album chips folded into this one (with their ``or``)."""


def _rank(readings: Sequence[Reading], pick: frozenset[str]) -> list[Reading]:
    order = {k: i for i, k in enumerate(KIND_ORDER)}
    ranked = sorted(readings, key=lambda r: (order[r.chip_kind], -r.photos))
    chosen = [r for r in ranked if r.chip_id in pick]
    return chosen + [r for r in ranked if r not in chosen]


def _claims(
    words: Sequence[str],
    vocab: Vocabulary,
    ctx: Context,
    dated: Sequence[tuple[int, int, Reading]],
    pick: frozenset[str],
) -> list[Found]:
    """Longest run first; one span's readings together; a claimed word is not matched again."""
    cams = camera_index(vocab.cameras, ctx.words)
    spans: dict[tuple[int, int], list[Reading]] = {}
    for s, e, reading in dated:
        spans.setdefault((s, e), []).append(reading)
    for s, e in candidates(words):
        readings = _readings(tuple(words[s:e]), vocab, cams, ctx.words)
        if readings:
            spans.setdefault((s, e), []).extend(readings)
    taken = [False] * len(words)
    found: list[Found] = []
    for (s, e), readings in sorted(
        spans.items(), key=lambda kv: (-(kv[0][1] - kv[0][0]), kv[0][0])
    ):
        if any(taken[s:e]):
            continue
        first, *rest = _rank(readings, pick)
        found.append(Found(s, e, first, tuple(rest)))
        taken[s:e] = [True] * (e - s)
    return sorted(found, key=lambda f: f.start)


@dataclass(frozen=True)
class ParsedChip:
    """One chip: its readings (one, or the parts of an ``or``/``not`` chip), its shape, the words as
    typed. ``shape`` is ``one``, ``any_people``, ``rule_any`` or ``rule_none``."""

    shape: str
    readings: tuple[Reading, ...]
    typed: str
    alternatives: tuple[Reading, ...] = ()

    @property
    def kind(self) -> str:
        if self.shape.startswith('rule'):
            return 'rule'
        return self.readings[0].chip_kind

    @property
    def rule(self) -> dict[str, Any] | None:
        """The ``library_rule/1`` of a rule chip, ``None`` for the other shapes."""
        if not self.shape.startswith('rule'):
            return None
        return rule_of('any' if self.shape == 'rule_any' else 'none', self.readings)

    @property
    def terms(self) -> dict[str, Any]:
        """The filter terms of the chip (a rule chip holds only ``rule``)."""
        if self.shape == 'any_people':
            return {'person_any': [r.value for r in self.readings]}
        if self.shape.startswith('rule'):
            return {'rule': json.dumps(self.rule, separators=(',', ':'), sort_keys=True)}
        return dict(self.readings[0].terms)

    @property
    def chip_id(self) -> str:
        if self.shape == 'any_people':
            return 'person:' + ','.join(r.value for r in self.readings)
        if self.shape.startswith('rule'):
            digest = hashlib.sha256(self.terms['rule'].encode()).hexdigest()
            return f'rule:{digest[:12]}'
        return self.readings[0].chip_id


_RULE_FIELD = {
    'person': 'person',
    'place': 'place',
    'keyword': 'keyword',
    'class_name': 'class_name',
    'camera_model': 'camera_model',
}


def rule_of(match: str, parts: Sequence[Reading]) -> dict[str, Any] | None:
    """A ``library_rule/1`` that holds ``parts`` (any of them, or none of them), the values of one
    field together; ``None`` when a part has no rule field: an album has none, and a meaning is
    refused in a filter's rule (``filter_rule`` checks it as a smart album's rule)."""
    merged: dict[str, dict[str, Any]] = {}
    for part in parts:
        for name, value in part.terms.items():
            if name in _RULE_FIELD:
                op = 'in' if name == 'camera_model' else 'contains_any'
                cond = merged.setdefault(name, {'field': _RULE_FIELD[name], 'op': op, 'value': []})
                cond['value'] += [v for v in value if v not in cond['value']]
            elif name == 'taken_from':
                merged['taken_at'] = {
                    'field': 'taken_at',
                    'op': 'between',
                    'value': [part.terms['taken_from'], part.terms['taken_to']],
                }
            elif name != 'taken_to':
                return None
        if not part.terms:
            return None
    return {'match': match, 'rules': list(merged.values())}


_ALL_OF = ('person', 'class_name', 'keyword')
_ANY_OF = ('place', 'camera_model', 'person_any')


def merge_terms(chips: Sequence[ParsedChip]) -> dict[str, Any]:
    """The chips' filter terms as one flat AND (INTERFACE section 3): person, class and keyword hold
    all of their values, place and camera any of them, a date or an album one value; several rule
    chips are ANDed as groups."""
    out: dict[str, Any] = {}
    rules: list[Any] = []
    for chip in chips:
        for name, value in chip.terms.items():
            if name in (*_ALL_OF, *_ANY_OF):
                out[name] = [*out.get(name, []), *(v for v in value if v not in out.get(name, []))]
            elif name == 'rule':
                rules.append(json.loads(value))
            else:
                out[name] = value
    if len(rules) == 1:
        out['rule'] = json.dumps(rules[0], separators=(',', ':'), sort_keys=True)
    elif rules:
        groups = {'match': 'all', 'rules': [{'group': r} for r in rules]}
        out['rule'] = json.dumps(groups, separators=(',', ':'), sort_keys=True)
    return out


@dataclass(frozen=True)
class Parsed:
    """The chips and the leftover words (as typed, in order)."""

    chips: tuple[ParsedChip, ...]
    words: tuple[str, ...]


def _fold_seconds(words: Sequence[str], found: Sequence[Found], ctx: Context) -> list[Found]:
    """A second date or album chip becomes an alternative of the first; its words (and the ``or``
    before it) go with the first chip."""
    first: dict[str, int] = {}
    out: list[Found] = []
    for f in found:
        kind = f.reading.chip_kind
        if kind in ('date', 'album'):
            if kind in first:
                keep = out[first[kind]]
                lo = f.start - 1 if _at(words, f.start - 1) in ctx.words.any_words else f.start
                out[first[kind]] = replace(
                    keep,
                    alternatives=(*keep.alternatives, f.reading),
                    folded=(*keep.folded, (lo, f.end)),
                )
                continue
            first[kind] = len(out)
        out.append(f)
    return out


def _chains(words: Sequence[str], found: Sequence[Found], ctx: Context) -> list[list[Found]]:
    chains: list[list[Found]] = []
    for f in found:
        if (
            chains
            and f.start - chains[-1][-1].end == 1
            and words[f.start - 1] in ctx.words.any_words
        ):
            chains[-1].append(f)
        else:
            chains.append([f])
    return chains


def _negator(words: Sequence[str], chain: Sequence[Found], ctx: Context) -> int | None:
    """The ``not`` or ``without`` before the chain (little words may stand between)."""
    j = chain[0].start - 1
    while j >= 0 and words[j] in ctx.words.little:
        j -= 1
    return j if j >= 0 and words[j] in ctx.words.none_words else None


def _shape(chain: Sequence[Found], *, negated: bool) -> tuple[list[tuple[str, list[Found]]], bool]:
    """The chips of a chain as (shape, parts), and whether the chain's ``or`` and ``not`` words are
    taken. A chain no rule can hold (an album, a meaning inside an ``or`` or after ``not``) gives no
    chip at all: a flat chip would search the opposite of the sentence, so its words stay words."""
    readings = [f.reading for f in chain]
    kinds = {f.reading.chip_kind for f in chain}
    singles = [('one', [f]) for f in chain]
    if negated:
        if rule_of('none', readings):
            return [('rule_none', list(chain))], True
        return [], False
    if len(chain) == 1:
        return singles, False
    if kinds == {'person'}:
        return [('any_people', list(chain))], True
    if kinds in ({'place'}, {'camera'}):
        return singles, True
    if rule_of('any', readings):
        return [('rule_any', list(chain))], True
    return [], False


def _assemble(
    tokens: Sequence[Token], found: Sequence[Found], ctx: Context, drop: frozenset[str]
) -> Parsed:
    words = [t.word for t in tokens]
    used = [False] * len(words)
    claimed = [False] * len(words)
    chips: list[ParsedChip] = []
    for chain in _chains(words, _fold_seconds(words, found, ctx), ctx):
        neg = _negator(words, chain, ctx)
        shapes, consumed = _shape(chain, negated=neg is not None)
        if consumed:
            for a, b in itertools.pairwise(chain):
                if b.start - a.end == 1:
                    used[a.end] = True
            if neg is not None:
                used[neg] = True
        for shape, parts in shapes:
            lo = neg if neg is not None and shape == 'rule_none' else parts[0].start
            while lo > 0 and words[lo - 1] in ctx.words.little and not claimed[lo - 1]:
                lo -= 1
            hi = parts[-1].end
            extra = [span for p in parts for span in p.folded]
            typed = ' '.join([_typed(tokens[lo:hi]), *(_typed(tokens[a:b]) for a, b in extra)])
            chip = ParsedChip(
                shape,
                tuple(p.reading for p in parts),
                typed,
                parts[0].alternatives if shape == 'one' else (),
            )
            claimed[lo:hi] = [True] * (hi - lo)
            if chip.chip_id in drop:
                continue
            chips.append(chip)
            for p in parts:
                if p.reading.kind != 'meaning':
                    used[p.start : p.end] = [True] * (p.end - p.start)
            for lo2, hi2 in extra:
                used[lo2:hi2] = [True] * (hi2 - lo2)
    left = [
        t for i, t in _first_of_word(tokens) if not used[i] and words[i] not in ctx.words.little
    ]
    return Parsed(tuple(chips), tuple(t.typed for t in left))


def parse(
    text: str,
    vocab: Vocabulary,
    ctx: Context,
    *,
    drop: Iterable[str] = (),
    pick: Iterable[str] = (),
) -> Parsed:
    """One sentence into chips and leftover words. ``drop`` names chips taken away (their words
    return to the leftover words, and nothing else takes the span); ``pick`` names the alternatives
    chosen in place of the reading first taken."""
    tokens = split(text)
    words = [t.word for t in tokens]
    dated = dates_in(words[:MAX_WORDS], ctx)
    dated += _phrase_dates(text, tokens, ctx, dated)
    found = _claims(words, vocab, ctx, dated, frozenset(pick))
    return _assemble(tokens, found, ctx, frozenset(drop))

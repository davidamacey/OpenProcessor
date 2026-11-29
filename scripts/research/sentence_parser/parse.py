"""Arm A of run RQ1: a rule parser that splits a typed sentence into chips and leftover words.

Pure functions, no database, no model: ``tokens``, ``candidates``, ``match_vocabulary``, ``dates_in``
and ``assemble`` (composed by ``parse``). The rules are those of chapters/10_lanes/INTERFACE.md
section 3 as the set brief (``sets/brief.md``) states them. ``dateparser`` is used only for date phrases
our own rules do not cover, behind ``dateparser_dates`` and the confidence filter ``accept_dateparser``.
"""

from __future__ import annotations

import calendar
import datetime as dt
import itertools
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


MAX_RUN = 4
MAX_WORDS = 60
KIND_ORDER = ('date', 'person', 'place', 'camera', 'album', 'keyword', 'class', 'meaning')
MODEL_STOP = frozenset({'one', 'pro', 'max', 'plus', 'mini', 'mark'})
MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name} | {'sept': 9}
NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        [
            'zero',
            'one',
            'two',
            'three',
            'four',
            'five',
            'six',
            'seven',
            'eight',
            'nine',
            'ten',
            'eleven',
            'twelve',
        ]
    )
}
SEASONS_NORTH = {
    'winter': (12, 2),
    'spring': (3, 5),
    'summer': (6, 8),
    'autumn': (9, 11),
    'fall': (9, 11),
}
SEASONS_SOUTH = {
    'summer': (12, 2),
    'autumn': (3, 5),
    'fall': (3, 5),
    'winter': (6, 8),
    'spring': (9, 11),
}


def fold(text: str) -> str:
    """Case and accents folded; a possessive ``'s`` dropped."""
    text = text.replace('\u2019', "'")
    text = re.sub(r"(?<=\w)'s\b", '', text)
    decomposed = unicodedata.normalize('NFKD', text.casefold())
    return ''.join(c for c in decomposed if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    """The folded words of ``text``: runs of letters and digits."""
    return re.findall(r'[a-z0-9]+', fold(text))


def candidates(words: list[str]) -> list[tuple[int, int]]:
    """Every run of 1 to 4 words of the first 60 words, longest first, then left to right."""
    n = min(len(words), MAX_WORDS)
    return [(i, i + k) for k in range(MAX_RUN, 0, -1) for i in range(n - k + 1)]


def _singular(run: tuple[str, ...]) -> list[tuple[str, ...]]:
    """The run itself and the run with a final ``s`` or ``es`` taken off its last word."""
    out = [run]
    last = run[-1]
    if last.endswith('es') and len(last) > 3:
        out.append((*run[:-1], last[:-2]))
    if last.endswith('s') and len(last) > 2:
        out.append((*run[:-1], last[:-1]))
    return out


@dataclass
class Reading:
    kind: str
    value: Any
    photos: int = 0
    label: str = ''


@dataclass
class Index:
    """The vocabulary as dictionaries keyed by folded word tuples."""

    exact: dict[str, dict[tuple[str, ...], list[Reading]]] = field(default_factory=dict)
    plural: dict[str, dict[tuple[str, ...], list[Reading]]] = field(default_factory=dict)
    make_forms: dict[tuple[str, ...], str] = field(default_factory=dict)
    model_prefixes: set[tuple[str, ...]] = field(default_factory=set)
    little: frozenset[str] = frozenset()
    home_latitude: float = 1.0
    first_year: int = 1900
    today: dt.date = dt.date(2026, 7, 15)


def _add(ix: Index, kind: str, key: str, reading: Reading, *, plural: bool = False) -> None:
    t = tuple(tokens(key))
    if t:
        ix.exact.setdefault(kind, {}).setdefault(t, []).append(reading)
        if plural:
            ix.plural.setdefault(kind, {}).setdefault(t, []).append(reading)


def _index_cameras(ix: Index, vocab: dict[str, Any]) -> None:
    for form, make in vocab['make_forms'].items():
        ix.make_forms[tuple(tokens(form))] = make
    for cam in vocab['cameras']:
        toks = tokens(cam['model'])
        forms = [toks]
        make_first = tokens(cam['make'])[:1]
        if make_first and toks[:1] == make_first and len(toks) > 1:
            forms.append(toks[1:])  # the model without its make word: "eos r5" of "Canon EOS R5"
        for f in forms:
            for k in range(1, len(f) + 1):
                ix.model_prefixes.add(tuple(f[:k]))


def build_index(vocab: dict[str, Any]) -> Index:
    ix = Index(little=frozenset(vocab['little_words']))
    ix.home_latitude = vocab.get('home_latitude', 1.0)
    ix.first_year = vocab.get('library_first_year', 1900)
    ix.today = dt.date.fromisoformat(vocab['library_day'])
    for p in vocab['people']:
        _add(ix, 'person', p['name'], Reading('person', p['id'], p['photos']))
    for p in vocab['places']:
        _add(ix, 'place', p['name'], Reading('place', p['key'], p['photos']))
    for a in vocab['albums']:
        _add(ix, 'album', a['title'], Reading('album', a['id']))
    for k in vocab['keywords']:
        _add(ix, 'keyword', k['name'], Reading('keyword', k['name'], k['photos']), plural=True)
    for c in vocab['classes']:
        _add(ix, 'class', c, Reading('class', c), plural=True)
    for m in vocab['meanings']:
        for key in (m['name'], m['label'], *m['phrases']):
            _add(ix, 'meaning', key, Reading('meaning', m['name']), plural=True)
    _index_cameras(ix, vocab)
    return ix


def _camera_model_ok(run: tuple[str, ...]) -> bool:
    if len(run) == 1:
        w = run[0]
        return len(w) >= 3 and w not in MODEL_STOP
    return True


def match_vocabulary(run: tuple[str, ...], ix: Index) -> list[Reading]:
    """Every vocabulary reading of one run of words, in kind order (dates are found elsewhere)."""
    out: list[Reading] = []
    for kind in ('person', 'place'):
        out += ix.exact.get(kind, {}).get(run, [])
    if run in ix.make_forms:
        out.append(Reading('camera_make', ix.make_forms[run]))
    elif run in ix.model_prefixes and _camera_model_ok(run):
        out.append(Reading('camera_model', ' '.join(run)))
    out += ix.exact.get('album', {}).get(run, [])
    for kind in ('keyword', 'class', 'meaning'):
        seen = False
        for variant in _singular(run):
            table = ix.exact.get(kind, {}) if variant == run else ix.plural.get(kind, {})
            hits = table.get(variant, [])
            if hits:
                out += hits[:1]
                seen = True
                break
        del seen
    return out


# ---------------------------------------------------------------- dates


def _month_span(year: int, month: int) -> tuple[dt.date, dt.date]:
    return dt.date(year, month, 1), dt.date(year, month, calendar.monthrange(year, month)[1])


def _season_span(
    table: dict[str, tuple[int, int]], name: str, year: int
) -> tuple[dt.date, dt.date]:
    """The season that starts in ``year`` (a winter that starts in December ends in the next year)."""
    start_m, end_m = table[name]
    end_year = year + 1 if end_m < start_m else year
    return dt.date(year, start_m, 1), _month_span(end_year, end_m)[1]


def _latest_season(
    table: dict[str, tuple[int, int]], name: str, today: dt.date, *, ended: bool
) -> tuple[dt.date, dt.date]:
    for year in range(today.year, today.year - 3, -1):
        s, e = _season_span(table, name, year)
        if (e < today) if ended else (s <= today):
            return s, e
    raise ValueError(name)


def _week_of(day: dt.date) -> tuple[dt.date, dt.date]:
    monday = day - dt.timedelta(days=day.weekday())
    return monday, monday + dt.timedelta(days=6)


def _shift_month(today: dt.date, n: int) -> tuple[dt.date, dt.date]:
    idx = today.year * 12 + today.month - 1 - n
    return _month_span(idx // 12, idx % 12 + 1)


def _num(word: str) -> int | None:
    if word.isdigit() and len(word) <= 2:
        return int(word)
    if word in NUMBER_WORDS and word != 'zero':
        return NUMBER_WORDS[word]
    if word in ('a', 'an'):
        return 1
    return None


def _is_year(word: str, ix: Index) -> bool:
    return len(word) == 4 and word.isdigit() and ix.first_year <= int(word) <= ix.today.year


def _ordinal_day(word: str) -> int | None:
    m = re.fullmatch(r'(\d{1,2})(st|nd|rd|th)?', word)
    if m and 1 <= int(m.group(1)) <= 31:
        return int(m.group(1))
    return None


Hit = tuple[int, dt.date, dt.date]  # (end index, from, to)


def _at(w: list[str], k: int) -> str:
    return w[k] if 0 <= k < len(w) else ''


def _past_year(month: int, today: dt.date) -> int:
    """The year of the latest ``month`` that has started on or before ``today``."""
    return today.year if month <= today.month else today.year - 1


def _day_month(w: list[str], i: int, ix: Index) -> Hit | None:
    """``5 june 2018`` and ``5 june``."""
    day = _ordinal_day(w[i])
    if day is None or len(w[i]) == 4 or _at(w, i + 1) not in MONTHS:
        return None
    month = MONTHS[w[i + 1]]
    if _is_year(_at(w, i + 2), ix):
        return i + 3, *_one(int(w[i + 2]), month, day)
    return i + 2, *_one(_past_year(month, ix.today), month, day)


def _month(w: list[str], i: int, ix: Index) -> Hit | None:
    """``june 5th 2018``, ``june 2018`` and ``june``; the verb ``may`` needs a year, a day or ``in``."""
    a, nxt = w[i], _at(w, i + 1)
    if a not in MONTHS:
        return None
    if a == 'may' and not (
        _is_year(nxt, ix) or _ordinal_day(nxt) is not None or _at(w, i - 1) == 'in'
    ):
        return None
    month = MONTHS[a]
    d2 = _ordinal_day(nxt)
    if d2 is not None and not _is_year(nxt, ix) and _is_year(_at(w, i + 2), ix):
        return i + 3, *_one(int(w[i + 2]), month, d2)
    if _is_year(nxt, ix):
        return i + 2, *_month_span(int(nxt), month)
    return i + 1, *_month_span(_past_year(month, ix.today), month)


def _season(w: list[str], i: int, ix: Index) -> Hit | None:
    """``summer 2019``, ``last summer`` and ``this summer``."""
    table = SEASONS_SOUTH if ix.home_latitude < 0 else SEASONS_NORTH
    a, nxt = w[i], _at(w, i + 1)
    if a in table and _is_year(nxt, ix):
        return i + 2, *_season_span(table, a, int(nxt))
    if a in ('last', 'this') and nxt in table:
        return i + 2, *_latest_season(table, nxt, ix.today, ended=(a == 'last'))
    return None


def _last_period(w: list[str], i: int, ix: Index) -> Hit | None:
    """``last week``, ``last weekend``, ``last month``, ``last year`` and ``yesterday``."""
    today = ix.today
    if w[i] == 'yesterday':
        return i + 1, today - dt.timedelta(days=1), today - dt.timedelta(days=1)
    if w[i] != 'last':
        return None
    unit = _at(w, i + 1)
    if unit == 'week':
        return i + 2, *_week_of(today - dt.timedelta(days=7))
    if unit == 'month':
        return i + 2, *_shift_month(today, 1)
    if unit == 'year':
        return i + 2, dt.date(today.year - 1, 1, 1), dt.date(today.year - 1, 12, 31)
    if unit == 'weekend':
        sat = today - dt.timedelta(days=(today.weekday() - 5) % 7 or 7)
        return i + 2, sat, sat + dt.timedelta(days=1)
    return None


def _ago(w: list[str], i: int, ix: Index) -> Hit | None:
    """``3 weeks ago``: a day for days, the Monday-to-Sunday week, the calendar month or year."""
    count, unit = _num(w[i]), _at(w, i + 1)
    if (
        count is None
        or _at(w, i + 2) != 'ago'
        or unit.rstrip('s') not in ('day', 'week', 'month', 'year')
    ):
        return None
    today, unit = ix.today, unit.rstrip('s')
    if unit == 'day':
        d = today - dt.timedelta(days=count)
        return i + 3, d, d
    if unit == 'week':
        return i + 3, *_week_of(today - dt.timedelta(days=7 * count))
    if unit == 'month':
        return i + 3, *_shift_month(today, count)
    return i + 3, dt.date(today.year - count, 1, 1), dt.date(today.year - count, 12, 31)


def _year(w: list[str], i: int, ix: Index) -> Hit | None:
    if _is_year(w[i], ix):
        return i + 1, dt.date(int(w[i]), 1, 1), dt.date(int(w[i]), 12, 31)
    return None


_DATE_RULES = (_day_month, _month, _season, _last_period, _ago, _year)


def _date_at(w: list[str], i: int, ix: Index) -> Hit | None:
    """The first own-rule date phrase starting at word ``i``, longest rule first."""
    for rule in _DATE_RULES:
        hit = rule(w, i, ix)
        if hit:
            return hit
    return None


def _one(year: int, month: int, day: int) -> tuple[dt.date, dt.date]:
    try:
        d = dt.date(year, month, day)
    except ValueError:
        d = _month_span(year, month)[0]
    return d, d


def dates_in(words: list[str], ix: Index) -> list[tuple[int, int, dt.date, dt.date]]:
    """Own-rule date phrases as (start, end, from, to), non-overlapping, left to right."""
    found: list[tuple[int, int, dt.date, dt.date]] = []
    i = 0
    while i < len(words):
        hit = _date_at(words, i, ix)
        if hit:
            end, a, b = hit
            found.append((i, end, a, b))
            i = end
        else:
            i += 1
    return found


# ------------------------------------------------------- dateparser arm


TIME_OF_DAY = re.compile(
    r'\d\s*(am|pm)\b|\d:\d|\b(noon|midnight|morning|afternoon|evening|night)\b'
)


def accept_dateparser(phrase: str) -> bool:
    """The confidence rule for a phrase ``search_dates`` returns beyond our own rules: at least 4
    letters or digits, a digit, a month name or a relative word in it (a bare weekday, ``now``, ``may``
    or ``sat`` is not enough), and no time of day."""
    p = phrase.casefold()
    if len(re.sub(r'\W', '', p)) < 4 or TIME_OF_DAY.search(p):
        return False
    return bool(
        re.search(r'\d', p)
        or any(m in p.split() for m in MONTHS)
        or re.search(r'\b(ago|yesterday|today|tomorrow|last|next)\b', p)
    )


def _range_of_period(day: dt.date, period: str) -> tuple[dt.date, dt.date]:
    """The span a dateparser ``period`` (day, week, month, year) means around the date it returned."""
    if period == 'week':
        return _week_of(day)
    if period == 'month':
        return _month_span(day.year, day.month)
    if period == 'year':
        return dt.date(day.year, 1, 1), dt.date(day.year, 12, 31)
    return day, day


def _trimmed(words: list[str], ix: Index) -> list[str]:
    """``search_dates`` returns the phrase with the words around it ("from 2021, the"): little words go."""
    lo, hi = 0, len(words)
    while lo < hi and words[lo] in ix.little | {'the'}:
        lo += 1
    while hi > lo and words[hi - 1] in ix.little | {'the'}:
        hi -= 1
    return words[lo:hi]


def dateparser_dates(text: str, ix: Index) -> list[tuple[str, dt.date, dt.date]]:
    """Date phrases of ``text`` by dateparser.search.search_dates (English only, past dates preferred),
    each with the span of its ``period`` as ``DateDataParser`` reports it."""
    import dateparser.search  # imported here: the one third-party dependency, absent in unit tests of the rest
    from dateparser.date import DateDataParser

    settings = {
        'RELATIVE_BASE': dt.datetime.combine(ix.today, dt.time(12, 0)),
        'PREFER_DATES_FROM': 'past',
    }
    found = dateparser.search.search_dates(text, languages=['en'], settings=settings)
    ddp = DateDataParser(languages=['en'], settings=settings)
    out: list[tuple[str, dt.date, dt.date]] = []
    for phrase, when in found or []:
        data = ddp.get_date_data(phrase)
        period = data['period'] if data['date_obj'] else 'day'
        a, b = _range_of_period(when.date(), period)
        out.append((phrase, a, b))
    return out


# -------------------------------------------------------------- assembly


@dataclass
class Chip:
    kind: str
    value: Any
    start: int
    end: int
    alternatives: list[Reading] = field(default_factory=list)
    drop: bool = False


def _claims(
    words: list[str], ix: Index, dated: list[tuple[int, int, dt.date, dt.date]], order: str
) -> list[Chip]:
    """Longest run first; ties by kind order; a claimed word is not matched again."""
    spans: list[tuple[int, int, int, list[Reading]]] = []  # (length, start, end, readings)
    for s, e, a, b in dated:
        spans.append((e - s, s, e, [Reading('date', f'{a.isoformat()}..{b.isoformat()}')]))
    for s, e in candidates(words):
        readings = match_vocabulary(tuple(words[s:e]), ix)
        if readings:
            spans.append((e - s, s, e, readings))
    spans.sort(key=lambda t: (-t[0], t[1]))
    taken = [False] * len(words)
    chips: list[Chip] = []
    for _, s, e, readings in spans:
        if any(taken[s:e]):
            continue
        if order == 'photos':
            ranked = sorted(readings, key=lambda r: -r.photos)
        else:
            ranked = sorted(readings, key=lambda r: KIND_ORDER.index(r.kind.split('_')[0]))
        first = ranked[0]
        chips.append(Chip(first.kind, first.value, s, e, ranked[1:]))
        for i in range(s, e):
            taken[i] = True
    chips.sort(key=lambda c: c.start)
    return chips


def _chains(words: list[str], chips: list[Chip], used: list[bool]) -> list[list[Chip]]:
    """Chips joined by ``or`` into chains; a second date or album chip is folded away (its words are taken)."""
    seen_single: set[str] = set()
    chains: list[list[Chip]] = []
    for c in chips:
        if c.kind in ('date', 'album'):
            if c.kind in seen_single:
                used[c.start : c.end] = [True] * (c.end - c.start)
                continue
            seen_single.add(c.kind)
        if chains and c.start - chains[-1][-1].end == 1 and words[chains[-1][-1].end] == 'or':
            chains[-1].append(c)
        else:
            chains.append([c])
    return chains


def _negated(words: list[str], chain: list[Chip], ix: Index) -> int | None:
    """The position of the ``not`` or ``without`` that stands before the chain (little words between)."""
    j = chain[0].start - 1
    while j >= 0 and words[j] in ix.little:
        j -= 1
    return j if j >= 0 and words[j] in ('not', 'without') else None


def _emit(chain: list[Chip], *, negated: bool) -> list[dict[str, Any]]:
    kinds = {c.kind for c in chain}
    parts = [[c.kind, c.value] for c in chain]
    if negated:
        return [{'kind': 'rule', 'value': {'match': 'none', 'parts': parts}}]
    if len(chain) == 1:
        return [{'kind': chain[0].kind, 'value': chain[0].value}]
    if kinds == {'person'}:
        return [{'kind': 'person_any', 'value': [c.value for c in chain]}]
    if kinds <= {'place'} or kinds <= {'camera_make', 'camera_model'}:
        return [{'kind': c.kind, 'value': c.value} for c in chain]
    return [{'kind': 'rule', 'value': {'match': 'any', 'parts': parts}}]


def assemble(words: list[str], chips: list[Chip], ix: Index) -> dict[str, Any]:
    """Chips (or / not / without applied, second date and album folded away), the leftover words and
    the words the chips took (``taken``)."""
    used = [False] * len(words)
    chains = _chains(words, chips, used)
    out: list[dict[str, Any]] = []
    for chain in chains:
        for c in chain:
            if c.kind != 'meaning':
                used[c.start : c.end] = [True] * (c.end - c.start)
        for a, _b in itertools.pairwise(chain):
            used[a.end] = True  # the word "or"
        neg = _negated(words, chain, ix)
        if neg is not None:
            used[neg] = True
        out += _emit(chain, negated=neg is not None)
    left = [w for i, w in enumerate(words) if not used[i] and w not in ix.little]
    return {'chips': out, 'words': left, 'taken': [w for i, w in enumerate(words) if used[i]]}


def parse(
    text: str, ix: Index, *, use_dateparser: bool = False, order: str = 'kind'
) -> dict[str, Any]:
    """One sentence into chips and words (arm A)."""
    words = tokens(text)
    dated = dates_in(words[:MAX_WORDS], ix)
    if use_dateparser:
        folded = fold(text)
        for phrase, a, b in dateparser_dates(folded, ix):
            if not accept_dateparser(phrase):
                continue
            ph = _trimmed(tokens(phrase), ix)
            if not ph:
                continue
            for i in range(len(words) - len(ph) + 1):
                if words[i : i + len(ph)] == ph and not any(
                    i < e and s < i + len(ph) for s, e, _, _ in dated
                ):
                    dated.append((i, i + len(ph), a, b))
                    break
        dated.sort()
    chips = _claims(words, ix, dated, order)
    return assemble(words, chips, ix)

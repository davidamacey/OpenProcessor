"""Dates of a sentence: the library's own rules (year, month, season, relative phrases against its
day) and ``dateparser`` for the phrases they do not cover."""

from __future__ import annotations

import calendar
import datetime as dt
import re
from typing import TYPE_CHECKING, Final

from src.domain.query_sentence_text import IDEOGRAPH, Context, Reading, load_words


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.query_sentence_text import Words

_IDEOGRAPHS: Final = re.compile(f'[{IDEOGRAPH}]')
SEASON_MONTHS: Final = {
    'north': {'winter': (12, 2), 'spring': (3, 5), 'summer': (6, 8), 'autumn': (9, 11)},
    'south': {'summer': (12, 2), 'autumn': (3, 5), 'winter': (6, 8), 'spring': (9, 11)},
}


def date_reading(a: dt.date, b: dt.date, label: str = '') -> Reading:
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


def word_at(w: Sequence[str], k: int) -> str:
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
    if day is None or len(w[i]) == 4 or word_at(w, i + 1) not in ctx.words.months:
        return None
    month = ctx.words.months[w[i + 1]]
    if _is_year(word_at(w, i + 2), ctx):
        return i + 3, *_one(int(w[i + 2]), month, day)
    return i + 2, *_one(_past_year(month, ctx.today), month, day)


def _month(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    """``june 5th 2018``, ``june 2018`` and ``june``; a month that is also a verb needs a year, a
    day or the cue word before it."""
    a, nxt = w[i], word_at(w, i + 1)
    if a not in ctx.words.months:
        return None
    if a in ctx.words.month_needs_cue and not (
        _is_year(nxt, ctx)
        or _ordinal_day(nxt) is not None
        or word_at(w, i - 1) in ctx.words.month_cue
    ):
        return None
    month = ctx.words.months[a]
    d2 = _ordinal_day(nxt)
    if d2 is not None and not _is_year(nxt, ctx) and _is_year(word_at(w, i + 2), ctx):
        return i + 3, *_one(int(w[i + 2]), month, d2)
    if _is_year(nxt, ctx):
        return i + 2, *_month_span(int(nxt), month)
    return i + 1, *_month_span(_past_year(month, ctx.today), month)


def _season(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    """``summer 2019``, ``last summer`` and ``this summer``."""
    table = SEASON_MONTHS['south' if ctx.southern else 'north']
    d = ctx.words.dates
    a, nxt = w[i], word_at(w, i + 1)
    if a in ctx.words.seasons and _is_year(nxt, ctx):
        return i + 2, *_season_span(table[ctx.words.seasons[a]], int(nxt))
    if a in d['last'] + d['this'] and nxt in ctx.words.seasons:
        months = table[ctx.words.seasons[nxt]]
        return i + 2, *_latest_season(months, ctx.today, ended=(a in d['last']))
    if d['last_after'] and a in ctx.words.seasons and nxt in d['last'] + d['this']:
        months = table[ctx.words.seasons[a]]
        return i + 2, *_latest_season(months, ctx.today, ended=(nxt in d['last']))
    return None


def _last_period(w: Sequence[str], i: int, ctx: Context) -> Hit | None:
    """``last week``, ``last weekend``, ``last month``, ``last year`` and ``yesterday``."""
    today, d = ctx.today, ctx.words.dates
    if w[i] in d['yesterday']:
        return i + 1, today - dt.timedelta(days=1), today - dt.timedelta(days=1)
    if w[i] in d['last']:
        unit = d['units'].get(word_at(w, i + 1))
    elif d['last_after'] and word_at(w, i + 1) in d['last']:
        unit = d['units'].get(w[i])
    else:
        return None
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
    count, unit = _count(w[i], ctx), d['units'].get(word_at(w, i + 1))
    if (
        count is None
        or unit not in ('day', 'week', 'month', 'year')
        or word_at(w, i + 2) not in d['ago']
    ):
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
            found.append((i, hit[0], date_reading(hit[1], hit[2])))
            i = hit[0]
        else:
            i += 1
    return found


# ------------------------------------------------------ dateparser: the rest


def accept_phrase(phrase: str, words: Words) -> bool:
    """The confidence rule for a phrase ``dateparser`` finds beyond our own rules: at least four
    letters or digits (two when it holds an ideograph), a digit, a month name or a relative word in it
    (a bare weekday, ``now`` or ``may`` is not enough), and no time of day."""
    p = phrase.casefold()
    d = words.dates
    floor = 2 if _IDEOGRAPHS.search(p) else 4
    suffix = '|'.join(map(re.escape, d['time_suffixes']))
    if (
        len(re.sub(r'\W', '', p)) < floor
        or re.search(rf'\d\s*({suffix})\b|\d:\d', p)
        or _has_any(p, d['time_of_day'])
    ):
        return False
    return bool(
        re.search(r'\d', p)
        or any(m in p.split() for m in words.months)
        or _has_any(p, d['relative_cues'])
    )


def _has_any(text: str, terms: Sequence[str]) -> bool:
    """Whether ``text`` holds one of ``terms``: a word of its own, or an ideograph term anywhere
    (ideographs have no word boundary)."""
    if not terms:
        return False
    pattern = '|'.join(
        re.escape(t) if _IDEOGRAPHS.search(t) else rf'\b{re.escape(t)}\b' for t in terms
    )
    return re.search(pattern, text) is not None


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

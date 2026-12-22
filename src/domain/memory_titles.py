"""Memory titles from filled templates (INTERFACE section 13): the table is a shipped file, one per
language (``examples/memory_titles/<lang>.json``), and no model writes a title unless run R8 adopted one.

A row is keyed by memory kind, event kind (``-`` for any) and variant. :func:`fill_title` takes the first
row of the chain *event kind and variant*, *event kind and plain*, *any event kind and variant*, *any
event kind and plain* whose placeholders every fact fills; a placeholder with no fact sends the title to
the next row of the chain, never to an empty string. Month names, list joining ("A, B and 3 more") and
plural forms ("1 year", "5 years") are in the same file, so no process locale and no package is needed.

Placeholders are ``{name}`` or ``{name:plural}``. ``month`` is the number 1 to 12, a list fact (``people``)
is joined, a number with a plural name takes the table's singular or plural form.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

PLAIN: Final = 'plain'
ANY_EVENT_KIND: Final = '-'
VARIANTS: Final = (
    'plain',
    'person',
    'group',
    'place',
    'two_places',
    'route',
    'region',
    'home',
    'month',
    'year',
    'span',
    'age',
    'reunion',
    'reunion_people',
    'first_place',
)
PAIR = 2
MIN_YEARS = 3
"""Distinct years the picks of a memory span before its title may say 'year by year' or 'over the years'."""
MAX_GROUP = 3
PLACE_FIELDS: Final = frozenset({'place', 'place_a', 'place_b', 'region'})
"""The placeholders that put the name of a place in a title."""
_KEPT_FIELDS: Final = ('event', 'person', 'people')
"""The facts of a title with a place that its row without one needs and only the title still holds."""
_NUMBERS: Final = ('day', 'year', 'first_year', 'last_year', 'age')
PERSON_SHARE = 0.5
GROUP_SHARE = 0.3
LISTED_NAMES = 2
"""Names a list longer than three shows before "and N more"."""
TABLE_DIR: Final = Path(__file__).resolve().parents[2] / 'examples' / 'memory_titles'
_PLACEHOLDER = re.compile(r'\{(\w+)(?::(\w+))?\}')


class TitleTableError(ValueError):
    """The table has no row that fills for these facts, or is not the language asked for."""


@lru_cache(maxsize=8)
def load_templates(language: str) -> dict[str, Any]:
    """The table of ``language`` (``examples/memory_titles/<language>.json``).

    Raises:
        TitleTableError: no file for the language.
    """
    path = TABLE_DIR / f'{language}.json'
    if not path.is_file():
        msg = f'no memory title file for the language {language!r}'
        raise TitleTableError(msg)
    table: dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    return table


def choose_variant(shares: Mapping[str, float], place: str | None) -> str:
    """The variant of a memory's chosen photos (section 13): ``group`` when two or three named people are
    each in at least 30 percent of them, ``person`` when one named person is in at least half, ``place``
    when a place is known, else ``plain``. ``shares`` maps a named person to the share of photos."""
    often = [name for name, share in shares.items() if share >= GROUP_SHARE]
    if 2 <= len(often) <= MAX_GROUP:
        return 'group'
    if any(share >= PERSON_SHARE for share in shares.values()):
        return 'person'
    return 'place' if place else PLAIN


def join_list(names: Sequence[str], table: Mapping[str, Any]) -> str:
    """ "A", "A and B", "A, B and C", then "A, B and 3 more" for a longer list."""
    words = table['list']
    n = len(names)
    if n == 0:
        return ''
    if n == 1:
        return names[0]
    if n == PAIR:
        return str(words['two'].format(a=names[0], b=names[1]))
    if n == MAX_GROUP:
        return str(words['three'].format(a=names[0], b=names[1], c=names[2]))
    return str(words['more'].format(a=names[0], b=names[1], n=n - LISTED_NAMES))


def why_line(kind: str, table: Mapping[str, Any]) -> str:
    """The sentence that says what a memory of ``kind`` is made from."""
    return str(table['why'][kind])


def why_lines(kind: str, terms: Mapping[str, float], table: Mapping[str, Any]) -> list[str]:
    """The sentences that say why a memory exists: what a memory of ``kind`` is made from, then one sentence for
    each graph term that fired (``terms``, as the build stored them), in the table's own order. A term the table has
    no words for says nothing."""
    words = table['why_terms']
    return [why_line(kind, table), *(str(words[name]) for name in words if terms.get(name))]


def years_line(years: Sequence[int], table: Mapping[str, Any]) -> str:
    """The line that says which years a memory's photos were taken in: the years listed, or the first
    and last of a long run ("Photos from 2018 to 2024")."""
    words = table['years']
    if len(years) > MAX_GROUP:
        return str(words['range'].format(first=years[0], last=years[-1]))
    return str(words['list'].format(years=join_list([str(y) for y in years], table)))


def day_line(day: dt.date, table: Mapping[str, Any]) -> str:
    """A day in the table's own date style ("December 13, 2020"), the one written wherever a title
    names a single day."""
    return str(
        table['dates']['day'].format(
            month=table['months'][day.month - 1], day=day.day, year=day.year
        )
    )


def plural(count: int, name: str, table: Mapping[str, Any]) -> str:
    """``count`` (with thousands separators) with the singular or plural form of ``name`` from the table."""
    forms = table['plurals'][name]
    return str(forms['one' if count == 1 else 'other'].format(n=f'{count:,}'))


def _value(name: str, spec: str | None, facts: Mapping[str, Any], table: Mapping[str, Any]) -> str:
    """The text of one placeholder, empty when the fact is missing."""
    fact = facts.get(name)
    if fact is None or fact in ('', []):
        return ''
    if name == 'month':
        return str(table['months'][int(fact) - 1])
    if isinstance(fact, (list, tuple)):
        return join_list([str(x) for x in fact], table)
    if spec is not None and isinstance(fact, int):
        return plural(fact, spec, table)
    return str(fact).strip()


def _fill(template: str, facts: Mapping[str, Any], table: Mapping[str, Any]) -> str | None:
    missing = False

    def one(found: re.Match[str]) -> str:
        nonlocal missing
        text = _value(found.group(1), found.group(2), facts, table)
        missing = missing or not text
        return text

    filled = _PLACEHOLDER.sub(one, template)
    return None if missing else filled


def _chain(event_kind: str | None, variant: str) -> list[tuple[str, str]]:
    kinds = [event_kind] if event_kind and event_kind != ANY_EVENT_KIND else []
    chain = [(k, v) for k in (*kinds, ANY_EVENT_KIND) for v in (variant, PLAIN)]
    return list(dict.fromkeys(chain))


def fill_title(
    kind: str,
    event_kind: str | None,
    variant: str,
    facts: Mapping[str, Any],
    templates: Mapping[str, Any],
    language: str,
) -> str:
    """The title of a memory of ``kind`` made from ``facts`` with the first row of the chain that fills.

    Raises:
        TitleTableError: ``templates`` is another language, the kind has no rows, or not even its plain
            row fills (a caller always gives ``month`` and ``year``, so only a broken table does this).
    """
    if templates.get('language') != language:
        msg = f'the title table is {templates.get("language")!r}, not {language!r}'
        raise TitleTableError(msg)
    rows = templates['rows'].get(kind)
    if rows is None:
        msg = f'the title table has no rows for the memory kind {kind!r}'
        raise TitleTableError(msg)
    for event, name in _chain(event_kind, variant):
        template = rows.get(event, {}).get(name)
        filled = None if template is None else _fill(template, facts, templates)
        if filled:
            return filled
    msg = f'no {kind!r} title row fills for the facts {sorted(facts)}'
    raise TitleTableError(msg)


def plain_title(
    kind: str,
    event_kind: str | None,
    facts: Mapping[str, Any],
    day: dt.date,
    templates: Mapping[str, Any],
) -> str:
    """The title of the plain row for a memory of ``kind`` that starts on ``day``, in the table's language; the
    day itself when no plain row fills from ``facts`` and the day."""
    dated = {'day': day.day, 'month': day.month, 'year': day.year, **facts}
    try:
        return fill_title(kind, event_kind, PLAIN, dated, templates, str(templates['language']))
    except TitleTableError:
        return day_line(day, templates)


def _shape(name: str, spec: str | None, templates: Mapping[str, Any]) -> str:
    """What one placeholder can hold in a filled title, as a pattern."""
    if name == 'month':
        return '|'.join(map(re.escape, templates['months']))
    if spec is not None:
        forms = templates['plurals'][spec].values()
        return '|'.join(re.escape(f).replace(re.escape('{n}'), r'\d[\d,]*') for f in forms)
    return r'\d+' if name in _NUMBERS else '.+?'


def _pattern(template: str, templates: Mapping[str, Any]) -> re.Pattern[str]:
    parts, end = [], 0
    for found in _PLACEHOLDER.finditer(template):
        name, spec = found.group(1), found.group(2)
        parts += [
            re.escape(template[end : found.start()]),
            f'(?P<{name}>{_shape(name, spec, templates)})',
        ]
        end = found.end()
    return re.compile(''.join([*parts, re.escape(template[end:])]))


def without_place(kind: str, title: str, day: dt.date, templates: Mapping[str, Any]) -> str | None:
    """``title``, made by the table for a memory of ``kind``, without its place: the plain row of the same
    event kind. ``None`` when the title names none: a row without a place made it (tried first, so a list of
    people is never read as two places), or no row did."""
    placed: list[tuple[int, str, dict[str, str]]] = []
    for event_kind, rows in templates['rows'].get(kind, {}).items():
        for template in rows.values():
            found = _pattern(template, templates).fullmatch(title)
            if found is None:
                continue
            if not PLACE_FIELDS & found.groupdict().keys():
                return None
            literal = len(_PLACEHOLDER.sub('', template))
            placed.append((literal, event_kind, found.groupdict()))
    if not placed:
        return None
    _literal, event_kind, held = max(placed, key=lambda p: p[0])
    facts: dict[str, Any] = {name: held[name] for name in _KEPT_FIELDS if name in held}
    return plain_title(kind, event_kind, facts, day, templates)


__all__ = [
    'ANY_EVENT_KIND',
    'PLACE_FIELDS',
    'PLAIN',
    'TABLE_DIR',
    'VARIANTS',
    'TitleTableError',
    'choose_variant',
    'fill_title',
    'join_list',
    'load_templates',
    'plain_title',
    'plural',
    'without_place',
]

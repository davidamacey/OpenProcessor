"""Grounding of a model's rule reply (INTERFACE section 4, item 2), as a pure function.

``ground(rule, context)`` walks a rule that ``validate_rule`` already accepted and returns the first
ungrounded value as an ``Ungrounded`` (its JSON path and a reason code, never the value itself, which a
model wrote), or ``None`` when every value is grounded:

* ``person`` and ``place`` values are placeholders of the request for that field: ids and keys come only
  from placeholders, never from the model;
* a ``keyword`` is a placeholder for a keyword, or a keyword the library holds; a ``class_name`` is a
  class of the library;
* a ``year`` is a year the question types or one inside a date the date rules derive from it; a
  ``taken_at`` range is one of those derived ranges, or a whole calendar year the question types;
* a ``text`` value is a substring of the folded question; ``favourite: true`` needs a favourite word.

Standard library only, besides the folding of the RQ1 parser, so lane L-Q2 can port it unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from scripts.research.sentence_parser.parse import fold, tokens


FAVOURITE_WORDS = frozenset(
    {'favourite', 'favourites', 'favorite', 'favorites', 'starred', 'loved'}
)
PLACEHOLDER_FIELDS = frozenset({'person', 'place'})
"""Fields whose values are only ever placeholders."""
SERVED_FIELDS = frozenset(
    {'taken_at', 'year', 'favourite', 'class_name', 'keyword', 'text', 'person', 'place'}
)
"""The fields a question reply may use: the ones of ``from_prompt.RULE_FIELDS`` plus person and place."""
_SPACES = re.compile(r'\s+')


@dataclass(frozen=True)
class Context:
    """What a reply is grounded against: the question and the library, never a model's words."""

    question: str
    placeholders: Mapping[str, tuple[str, str]]
    """Token (``[person 1]``) to (field, value): the field it fills and the id, key or name it stands for."""
    classes: frozenset[str]
    keywords: frozenset[str]
    date_ranges: tuple[tuple[str, str], ...]
    """The (first, last) ISO dates the date rules derive from the question."""


@dataclass(frozen=True)
class Ungrounded:
    path: str
    reason: str


def _folded(text: str) -> str:
    return _SPACES.sub(' ', fold(text)).strip()


def _values(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else [value]


def _year_ok(year: str, ctx: Context) -> bool:
    if year in tokens(ctx.question):
        return True
    return any(a[:4] <= year <= b[:4] for a, b in ctx.date_ranges)


def _range_ok(value: list[Any], ctx: Context) -> bool:
    first, last = (str(v) for v in value)
    if (first, last) in ctx.date_ranges:
        return True
    year = first[:4]
    return first == f'{year}-01-01' and last == f'{year}-12-31' and year in tokens(ctx.question)


def _placeholder_ok(value: Any, field: str, ctx: Context) -> bool:
    entry = ctx.placeholders.get(value) if isinstance(value, str) else None
    return entry is not None and entry[0] == field


def _reason(item: Mapping[str, Any], ctx: Context) -> str | None:
    """Why the condition is ungrounded, or ``None`` when it is grounded."""
    field, value = item['field'], item['value']
    if field not in SERVED_FIELDS:
        return 'field'
    if field in PLACEHOLDER_FIELDS:
        return (
            None if all(_placeholder_ok(v, field, ctx) for v in _values(value)) else 'placeholder'
        )
    if field == 'keyword':
        ok = all(
            _placeholder_ok(v, 'keyword', ctx) or _folded(str(v)) in ctx.keywords
            for v in _values(value)
        )
        return None if ok else 'keyword'
    if field == 'class_name':
        return None if all(_folded(str(v)) in ctx.classes for v in _values(value)) else 'class'
    if field == 'year':
        return None if all(_year_ok(str(v), ctx) for v in _values(value)) else 'year'
    if field == 'taken_at':
        return None if _range_ok(_values(value), ctx) else 'range'
    if field == 'text':
        folded = _folded(str(value))
        return None if folded and folded in _folded(ctx.question) else 'text'
    favourite_word = FAVOURITE_WORDS & set(tokens(ctx.question))
    return None if value is True and favourite_word else 'favourite'


def _walk(node: Mapping[str, Any], ctx: Context, path: str) -> Ungrounded | None:
    for i, item in enumerate(node['rules']):
        at = f'{path}rules[{i}]'
        if 'group' in item:
            found = _walk(item['group'], ctx, f'{at}.group.')
            if found is not None:
                return found
            continue
        reason = _reason(item, ctx)
        if reason is not None:
            return Ungrounded(f'{at}.value', reason)
    return None


def ground(rule: Mapping[str, Any], ctx: Context) -> Ungrounded | None:
    """The first ungrounded value of a valid ``rule``, or ``None`` when the whole rule is grounded."""
    return _walk(rule, ctx, '')

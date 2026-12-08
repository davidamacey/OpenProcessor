"""``library_rule/1``: the grammar of a saved rule, checked against the served rule fields.

A rule is a plain mapping ``{"match": "all" | "any" | "none", "rules": [...]}`` whose entries are a
condition ``{"field", "op", "value"}`` or a nested ``{"group": <rule>}``. :func:`validate_rule` checks
it against the rows the families serve (``RuleFieldSpecRow``, passed in: the domain does not import
the registry) and raises :class:`RuleError` with the JSON path of the first fault, so a stored rule is
always one the compiler can build (fail closed). The limits are :data:`MAX_DEPTH` levels of groups
and :data:`MAX_CONDITIONS` conditions in all.

A ``person`` condition whose value is exactly ``['forgotten']`` (what the erasure runner writes when
the person it named is forgotten) is accepted whether or not the people family is served, and
matches nothing. A field marked ``semantic`` (a meaning search) is refused in every kind but a
``saved_search``: its result is not a stable set. A saved search holds at most one, directly in a rule
that matches ``all``, and it is read by the search route only (:func:`split_meaning`), never compiled.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from src.domain.library_filter import parse_local, set_fields


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from src.domain.library_filter import LibraryFilterSpec
    from src.domain.library_rules_schema import RuleFieldSpecRow

RULE_VERSION = 'library_rule/1'
MAX_DEPTH = 3
MAX_CONDITIONS = 50
MATCHES = ('all', 'any', 'none')
FORGOTTEN = 'forgotten'
"""The value word of a person condition whose person was forgotten: it matches no photo."""
PERSON_FIELD = 'person'

MEANING_FIELD = 'meaning'
MEANING_MATCHES = 'matches'
MEANING_LIKE = 'like_photo'
SAVED_SEARCH_SENTENCE = 'open this saved search from search'
"""What a list says when it is asked to run a saved search as a smart album."""

_CONDITION_KEYS = frozenset({'field', 'op', 'value'})


class RuleError(ValueError):
    """A rule that does not follow ``library_rule/1`` or the served fields (``422 rule_invalid``)."""

    def __init__(self, message: str, path: str) -> None:
        super().__init__(f'{path}: {message}' if path else message)
        self.message = message
        self.path = path


def is_forgotten(field: str, value: Any) -> bool:
    """Whether a condition names only a forgotten person (it compiles to ``FALSE``)."""
    return field == PERSON_FIELD and value == [FORGOTTEN]


def _at(path: str, key: str) -> str:
    return f'{path}.{key}' if path else key


def _check_value(row: RuleFieldSpecRow, value: Any, path: str) -> None:
    kind = row.value_kind
    if kind == 'bool':
        ok = isinstance(value, bool)
    elif kind == 'number':
        ok = (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        )
    elif kind == 'text':
        ok = isinstance(value, str) and bool(value.strip())
    elif kind == 'string_list':
        ok = (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(v, str) and v for v in value)
            and (not row.choices or all(v in row.choices for v in value))
        )
    else:  # date_range
        ok = _date_range(value, row.field, path)
    if not ok:
        choices = f' (one or more of {", ".join(row.choices)})' if row.choices else ''
        msg = f'{row.field} takes a {kind} value{choices}'
        raise RuleError(msg, path)


def _date_range(value: Any, field: str, path: str) -> bool:
    if not isinstance(value, list) or len(value) != 2:
        return False
    if not all(isinstance(v, str) for v in value) or not any(value):
        return False
    for v in value:
        if v:
            try:
                parse_local(v, field=field)
            except ValueError as exc:
                raise RuleError(str(exc), path) from exc
    return True


def _check_condition(
    item: Mapping[str, Any], fields: Mapping[str, RuleFieldSpecRow], kind: str, path: str
) -> None:
    if set(item) != _CONDITION_KEYS:
        msg = 'a condition has exactly field, op and value'
        raise RuleError(msg, path)
    field, op, value = item['field'], item['op'], item['value']
    if not isinstance(field, str) or not isinstance(op, str):
        msg = 'field and op are strings'
        raise RuleError(msg, path)
    if is_forgotten(field, value):
        return
    row = fields.get(field)
    if row is None:
        msg = f'unknown field {field!r}'
        raise RuleError(msg, _at(path, 'field'))
    if row.semantic and kind != 'saved_search':
        msg = f'{field} is a meaning search: only a saved search may hold it'
        raise RuleError(msg, _at(path, 'field'))
    if op not in row.operators:
        msg = f'unknown operator {op!r} for {field} (one of {", ".join(row.operators)})'
        raise RuleError(msg, _at(path, 'op'))
    _check_value(row, value, _at(path, 'value'))


def _walk(
    rule: Any,
    fields: Mapping[str, RuleFieldSpecRow],
    kind: str,
    path: str,
    depth: int,
    seen: list[int],
) -> None:
    if not isinstance(rule, dict):
        msg = 'a rule is an object with match and rules'
        raise RuleError(msg, path)
    if set(rule) != {'match', 'rules'}:
        msg = 'a rule has exactly match and rules'
        raise RuleError(msg, path)
    if rule['match'] not in MATCHES:
        msg = f'match is one of {", ".join(MATCHES)}'
        raise RuleError(msg, _at(path, 'match'))
    rules = rule['rules']
    if not isinstance(rules, list) or not rules:
        msg = 'rules is a list of at least one condition or group'
        raise RuleError(msg, _at(path, 'rules'))
    for i, item in enumerate(rules):
        at = f'{_at(path, "rules")}[{i}]'
        if isinstance(item, dict) and set(item) == {'group'}:
            if depth >= MAX_DEPTH:
                msg = f'groups nest at most {MAX_DEPTH} levels deep'
                raise RuleError(msg, _at(at, 'group'))
            _walk(item['group'], fields, kind, _at(at, 'group'), depth + 1, seen)
            continue
        if not isinstance(item, dict):
            msg = 'an entry is a condition or a group'
            raise RuleError(msg, at)
        seen[0] += 1
        if seen[0] > MAX_CONDITIONS:
            msg = f'a rule holds at most {MAX_CONDITIONS} conditions'
            raise RuleError(msg, at)
        _check_condition(item, fields, kind, at)


def _check_meaning(rule: Mapping[str, Any], fields: Mapping[str, RuleFieldSpecRow]) -> None:
    """A saved search's meaning search is one condition of the top of an ``all`` rule: the search route
    ranks by it and filters by the rest, which only an AND can mean."""

    def semantic(item: Mapping[str, Any]) -> bool:
        row = fields.get(item['field'])
        return row is not None and row.semantic

    total = sum(1 for c in conditions(rule) if semantic(c))
    top = [i for i, c in enumerate(rule['rules']) if 'group' not in c and semantic(c)]
    if total == 0:
        return
    if total > 1:
        msg = 'a saved search holds one meaning search'
        raise RuleError(msg, 'rules')
    if not top:
        msg = 'the meaning search sits directly in the rule, not in a group'
        raise RuleError(msg, 'rules')
    if rule['match'] != 'all':
        msg = 'a rule with a meaning search matches all of its conditions'
        raise RuleError(msg, 'match')


def validate_rule(rule: Any, fields: Mapping[str, RuleFieldSpecRow], *, kind: str) -> None:
    """Check ``rule`` against the served ``fields`` (by name) for a row of ``kind``
    (``smart_album``, ``saved_search`` or ``calendar_album``).

    Raises:
        RuleError: the first fault, with its JSON path (``rules[1].group.rules[0].value``).
    """
    _walk(rule, fields, kind, '', 1, [0])
    if kind == 'saved_search':
        _check_meaning(rule, fields)


def conditions(rule: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Every condition of a valid ``rule``, groups flattened, in order."""
    for item in rule['rules']:
        if 'group' in item:
            yield from conditions(item['group'])
        else:
            yield item


def values_of(rule: Mapping[str, Any], field: str) -> list[str]:
    """The string values every condition on ``field`` names (the class names a rule asks, so the
    request resolves their families once)."""
    out: list[str] = []
    for item in conditions(rule):
        if item['field'] == field and isinstance(item['value'], list):
            out.extend(v for v in item['value'] if isinstance(v, str))
    return out


def positive_values(rule: Mapping[str, Any], field: str) -> list[str]:
    """The string values the conditions on ``field`` ask for: those of ``contains_any`` and ``contains_all``, never
    the ones a ``contains_none`` leaves out. What a list opens a video at (the class or person the rule keeps)."""
    out: list[str] = []
    for item in conditions(rule):
        if (
            item['field'] == field
            and item['op'] != 'contains_none'
            and isinstance(item['value'], list)
        ):
            out.extend(v for v in item['value'] if isinstance(v, str))
    return out


def holds_meaning(rule: Mapping[str, Any]) -> bool:
    """Whether a valid ``rule`` holds a meaning search (then it is a search, not a set of photos SQL can name)."""
    return any(c['field'] == MEANING_FIELD for c in conditions(rule))


def split_meaning(rule: Mapping[str, Any]) -> tuple[Mapping[str, Any], dict[str, Any] | None]:
    """The meaning condition of a valid saved-search ``rule`` and the rest of the rule (``None`` when
    nothing else is left).

    Raises:
        ValueError: ``rule`` holds no meaning search.
    """
    kept = [c for c in rule['rules'] if 'group' in c or c['field'] != MEANING_FIELD]
    found = [c for c in rule['rules'] if 'group' not in c and c['field'] == MEANING_FIELD]
    if not found:
        msg = 'the rule holds no meaning search'
        raise ValueError(msg)
    return found[0], ({'match': rule['match'], 'rules': kept} if kept else None)


# a filter term -> (rule field, operator): what a saved search keeps of the search's filter; the
# operator is the one the family's clause runs, so the rule lists what the filter listed
_FILTER_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ('on_this_day', 'on_this_day', 'is'),
    ('class_name', 'class_name', 'contains_all'),
    ('place', 'place', 'contains_any'),
    ('camera_model', 'camera_model', 'in'),
    ('lens_model', 'lens_model', 'in'),
    ('keyword', 'keyword', 'contains_all'),
    ('favourite', 'favourite', 'is'),
    ('has_location', 'has_location', 'is'),
    ('text', 'text', 'matches'),
    ('person', 'person', 'contains_all'),
    ('person_any', 'person', 'contains_any'),
    ('event', 'event', 'in'),
    ('trip', 'trip', 'in'),
)
_FILTER_KEPT = frozenset(
    {'taken_from', 'taken_to', 'pick', 'rule', *(term for term, _f, _o in _FILTER_CONDITIONS)}
)


def conditions_of_filter(f: LibraryFilterSpec) -> list[dict[str, Any]]:
    """The rule conditions that list what the filter ``f`` lists, in a fixed order; a ``rule`` term is kept as
    one group.

    Raises:
        ValueError: a term the grammar cannot say (named), so a saved search never keeps less than was searched.
    """
    refused = sorted(set_fields(f) - _FILTER_KEPT - {'visibility'})
    if f.visibility != 'default':
        refused = sorted({*refused, 'visibility'})
    if refused:
        msg = f'these filter terms cannot be kept in a saved search: {", ".join(refused)}'
        raise ValueError(msg)
    out: list[dict[str, Any]] = []
    if f.taken_from is not None or f.taken_to is not None:
        out.append(
            {'field': 'taken_at', 'op': 'between', 'value': [f.taken_from or '', f.taken_to or '']}
        )
    for term, field, op in _FILTER_CONDITIONS:
        value = getattr(f, term)
        if value is None or value == () or (term == 'text' and not value.strip()):
            continue
        out.append(
            {'field': field, 'op': op, 'value': list(value) if isinstance(value, tuple) else value}
        )
    if f.pick is not None:
        out.append({'field': 'pick', 'op': 'in', 'value': [f.pick]})
    if f.rule is not None:
        out.append({'group': json.loads(f.rule)})
    return out


__all__ = [
    'FORGOTTEN',
    'MATCHES',
    'MAX_CONDITIONS',
    'MAX_DEPTH',
    'MEANING_FIELD',
    'MEANING_LIKE',
    'MEANING_MATCHES',
    'RULE_VERSION',
    'SAVED_SEARCH_SENTENCE',
    'RuleError',
    'conditions',
    'conditions_of_filter',
    'holds_meaning',
    'is_forgotten',
    'positive_values',
    'split_meaning',
    'validate_rule',
    'values_of',
]

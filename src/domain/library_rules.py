"""``library_rule/1``: the grammar of a saved rule, checked against the served rule fields.

A rule is a plain mapping ``{"match": "all" | "any" | "none", "rules": [...]}`` whose entries are a
condition ``{"field", "op", "value"}`` or a nested ``{"group": <rule>}``. :func:`validate_rule` checks
it against the rows the families serve (``RuleFieldSpecRow``, passed in: the domain does not import
the registry) and raises :class:`RuleError` with the JSON path of the first fault, so a stored rule is
always one the compiler can build (fail closed). The limits are :data:`MAX_DEPTH` levels of groups
and :data:`MAX_CONDITIONS` conditions in all.

A ``person`` condition whose value is exactly ``['forgotten']`` (what the erasure runner writes when
the person it named is forgotten) is accepted whether or not the people family is served, and
matches nothing. A field marked ``semantic`` (a meaning search) is refused in a ``smart_album``: its
result is not a stable set; a ``saved_search`` may hold it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from src.domain.library_filter import parse_local


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from src.domain.library_rules_schema import RuleFieldSpecRow

RULE_VERSION = 'library_rule/1'
MAX_DEPTH = 3
MAX_CONDITIONS = 50
MATCHES = ('all', 'any', 'none')
FORGOTTEN = 'forgotten'
"""The value word of a person condition whose person was forgotten: it matches no photo."""
PERSON_FIELD = 'person'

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
    if row.semantic and kind == 'smart_album':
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


def validate_rule(rule: Any, fields: Mapping[str, RuleFieldSpecRow], *, kind: str) -> None:
    """Check ``rule`` against the served ``fields`` (by name) for a row of ``kind``
    (``smart_album`` or ``saved_search``).

    Raises:
        RuleError: the first fault, with its JSON path (``rules[1].group.rules[0].value``).
    """
    _walk(rule, fields, kind, '', 1, [0])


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


__all__ = [
    'FORGOTTEN',
    'MATCHES',
    'MAX_CONDITIONS',
    'MAX_DEPTH',
    'RULE_VERSION',
    'RuleError',
    'conditions',
    'is_forgotten',
    'validate_rule',
    'values_of',
]

"""The rule fields and facets a library family serves: one row per field of ``library_rule/1``.

Each family of ``src/db/queries/library_filter/`` lists its own rows; the schema route
(``GET {L}/rules/schema``) and the rule validator read them from the registry, so a field is served
exactly when a family answers it. ``value_kind`` is one of the five editors the rule builder renders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ValueKind = Literal['bool', 'number', 'string_list', 'date_range', 'text']
VALUE_KINDS: tuple[ValueKind, ...] = ('bool', 'number', 'string_list', 'date_range', 'text')


@dataclass(frozen=True)
class RuleFieldSpecRow:
    """One served rule field.

    ``facet`` says the field's choices come from the facet of the same name; ``choices`` is a fixed
    closed list instead (``pick``); ``semantic`` marks a meaning search, refused in a smart album."""

    field: str
    label: str
    value_kind: ValueKind
    operators: tuple[str, ...]
    facet: bool = False
    choices: tuple[str, ...] = ()
    semantic: bool = False


@dataclass(frozen=True)
class FacetSpec:
    """One served facet over ``photo_state s``: the value (what the filter field takes) and label
    expressions, the joins that reach them, the test that keeps rows with a value, and whether a
    photo can join to the same value more than once (then photos are counted distinct). The facet
    of a rule field has the rule field's name."""

    value: str
    label: str
    joins: str
    test: str
    distinct: bool = False


__all__ = ['VALUE_KINDS', 'FacetSpec', 'RuleFieldSpecRow', 'ValueKind']

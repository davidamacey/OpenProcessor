"""The events family: a photo is kept when it is a member of one of the events (or trips) named.

A test is an ``EXISTS`` on ``membership_state`` (primary key ``entity_key, subject_kind,
subject_key``) of the entities the wire ids name; the ids are turned into keys once per statement by
an uncorrelated subquery on ``uq_entities_entity_id``, as ``album`` does, so the test is TRUE or
FALSE, never NULL. An id the library does not hold, or one of the other kind, matches nothing.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.domain.library_rules_schema import RuleFieldSpecRow
from src.domain.wire_ids import parse_dashed_set


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS = frozenset({'event', 'trip'})
RULE_FIELDS = (
    RuleFieldSpecRow('event', 'Event', 'string_list', ('in',)),
    RuleFieldSpecRow('trip', 'Trip', 'string_list', ('in',)),
)


def _ids(field: str, value: Any) -> list[uuid.UUID]:
    if not isinstance(value, list | tuple) or not value:
        msg = f'{field}: give a list of {field} ids'
        raise ValueError(msg)
    found = parse_dashed_set(value)
    if found is None:
        msg = f'{field}: give a list of {field} ids'
        raise ValueError(msg)
    return sorted(found)


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    if field not in FIELDS or op != 'in':
        msg = f'{field}: the operator {op!r} is not served'
        raise ValueError(msg)
    if scope.project_id is None:
        msg = f'{field}: an events filter needs the bound project'
        raise ValueError(msg)
    project = b.bind(scope.project_id, cast='uuid')
    wanted = ', '.join(b.bind(i, cast='uuid') for i in _ids(field, value))
    keys = (
        'ARRAY(SELECT entity_key FROM entities '  # nosec B608  constant fragments; values are bound
        f"WHERE project_id = {project} AND kind = '{field}' AND entity_id IN ({wanted}))"
    )
    return (
        'EXISTS (SELECT 1 FROM membership_state m WHERE m.project_id = s.project_id '  # nosec B608  constant fragments; values are bound
        f"AND m.subject_kind = 'photo' AND m.subject_key = s.photo_key AND m.entity_key = ANY({keys}))"
    )


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The ``event`` and ``trip`` fields of ``f``: photos in any of the events named, and in any of
    the trips named."""
    return [
        condition(name, 'in', list(value), scope, b)
        for name in ('event', 'trip')
        if (value := getattr(f, name))
    ]

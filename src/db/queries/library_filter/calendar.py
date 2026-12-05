"""The calendar family: two rule fields of a smart album or saved search, no filter field.

``holiday`` (``in``, holiday values): the photos taken on a day the named holidays fall on. A value is the holiday's
name with the days it was worked out to when the rule was saved (``domain/holidays.holiday_token``), so the condition
needs no country and no database: it is the yearly test of the exclusion rules (``annual_condition``). A value with
no days refuses the rule (fail closed) instead of guessing.

``calendar_event`` (``in`` with calendar entry ids, ``summary_contains`` with phrases): the photos that are members
of an event or trip a person *accepted* a calendar entry for. The matching entries' events are found by an
uncorrelated subquery on the stored ``calendar_matches`` (an entry by ``uq_calendar_events_event_id``, its matches by
``uq_calendar_matches_pair``), and the photos by the primary key of ``membership_state``, as the events family does,
so no photo is probed against an entry's window. A phrase is looked for in the title of an entry that is not private
or confidential (a rule must not read what a list hides) with ``position``, so no wildcard of a phrase is special.

``calendar_event`` with ``during`` (an album of kind ``calendar_album`` only, see :data:`ALBUM_EVENT_FIELD`): the photos
taken inside the entries' album windows. The windows were read with the album's rule into the scope
(``LibraryScope.calendar_albums``), so the test is plain ranges on ``s.taken_local`` (OR-ed for several entries) and
the list walks ``ix_photo_state_taken``; the photos are not looked up through any match. An entry that no longer
exists has no window and keeps no photo.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.exclusions import annual_condition
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.calendar_albums import DURING
from src.domain.holidays import parse_holiday_token
from src.domain.library_rules_schema import RuleFieldSpecRow
from src.domain.wire_ids import parse_dashed


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import LibraryFilterSpec

FIELDS: frozenset[str] = frozenset()
RULE_FIELDS = (
    RuleFieldSpecRow('holiday', 'Holiday', 'string_list', ('in',)),
    RuleFieldSpecRow('calendar_event', 'Calendar entry', 'string_list', ('in', 'summary_contains')),
)
ALBUM_EVENT_FIELD = RuleFieldSpecRow(
    'calendar_event', 'During the entry', 'string_list', ('in', 'summary_contains', DURING)
)
"""The row of ``calendar_event`` a rule of kind ``calendar_album`` is checked against: the served row plus ``during``.
No other kind may name ``during``, so the served rule schema (which is for those kinds) does not list it."""
MAX_VALUES = 50
HIDDEN_VISIBILITIES = ('private', 'confidential')


def _values(field: str, value: Any) -> list[str]:
    if not isinstance(value, list | tuple) or not value or len(value) > MAX_VALUES:
        msg = f'{field}: give between 1 and {MAX_VALUES} values'
        raise ValueError(msg)
    if not all(isinstance(v, str) and v.strip() for v in value):
        msg = f'{field}: every value is a non-empty string'
        raise ValueError(msg)
    return [v.strip() for v in value]


def _holiday(value: Any, b: Binder) -> str:
    days: set[int] = set()
    for token in _values('holiday', value):
        days.update(parse_holiday_token(token)[1])
    return annual_condition(sorted(days), b)


def _entry_ids(value: Any) -> list[uuid.UUID]:
    parsed = [parse_dashed(v) for v in _values('calendar_event', value)]
    found = {p for p in parsed if p is not None}
    if len(found) < len(set(parsed) - {None}) or None in parsed:
        msg = 'calendar_event: give calendar entry ids'
        raise ValueError(msg)
    return sorted(found)


def _accepted_events(op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    project = b.bind(scope.project_id, cast='uuid')
    if op == 'in':
        ids = ', '.join(b.bind(i, cast='uuid') for i in _entry_ids(value))
        where = f'c.calendar_event_id IN ({ids})'
    elif op == 'summary_contains':
        phrases = [p.casefold() for p in _values('calendar_event', value)]
        hidden = ', '.join(b.bind(v) for v in HIDDEN_VISIBILITIES)
        tests = ' OR '.join(f'position({b.bind(p)} IN lower(c.summary)) > 0' for p in phrases)
        where = f'c.visibility NOT IN ({hidden}) AND ({tests})'
    else:
        msg = f'calendar_event: the operator {op!r} is not served'
        raise ValueError(msg)
    return (
        'ARRAY(SELECT cm.event_entity_key FROM calendar_matches cm '  # nosec B608  constant fragments; values are bound
        'JOIN calendar_events c ON c.calendar_event_key = cm.calendar_event_key '
        f"WHERE cm.project_id = {project} AND c.project_id = {project} AND cm.state = 'accepted' "
        f'AND {where})'
    )


def _window(scope: FilterScope, entry_id: uuid.UUID) -> tuple[Any, Any] | None:
    if not isinstance(scope, LibraryScope):
        return None
    wanted = str(entry_id)
    return next(
        (a.windows[wanted] for a in scope.calendar_albums.values() if wanted in a.windows), None
    )


def _during(value: Any, scope: FilterScope, b: Binder) -> str:
    windows = [w for i in _entry_ids(value) if (w := _window(scope, i)) is not None]
    if not windows:
        return 'FALSE'
    ranges = ' OR '.join(
        f's.taken_local >= {b.bind(lo, cast="timestamp")} AND s.taken_local < {b.bind(hi, cast="timestamp")}'
        for lo, hi in windows
    )
    return f'(s.taken_local IS NOT NULL AND ({ranges}))'


def during_reach(rule: Mapping[str, Any], scope: FilterScope, b: Binder) -> str | None:
    """The ranges of the capture time a rule that must hold a ``during`` condition keeps its photos in, or
    ``None`` when the rule does not bound them (``any`` or ``none``, or no ``during`` among its entries):
    every photo the rule matches passes this test, so the album test may lead with it."""
    if rule['match'] != 'all':
        return None
    leaf = next(
        (
            item
            for item in rule['rules']
            if item.get('field') == 'calendar_event' and item.get('op') == DURING
        ),
        None,
    )
    return None if leaf is None else _during(leaf['value'], scope, b)


def single_window(
    rule: Mapping[str, Any], windows: Mapping[str, tuple[Any, Any]]
) -> tuple[Any, Any] | None:
    """The window ``[lo, hi)`` of an album whose whole rule is one ``during`` of one entry, or ``None`` for any
    other rule, or an entry that no longer exists (a page counts those through the album's own test).

    Raises:
        ValueError: a malformed entry id, named by its field.
    """
    items = rule['rules']
    if rule['match'] != 'all' or len(items) != 1:
        return None
    item = items[0]
    if item.get('field') != 'calendar_event' or item.get('op') != DURING:
        return None
    ids = _entry_ids(item['value'])
    return windows.get(str(ids[0])) if len(ids) == 1 else None


def _calendar_event(op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    if scope.project_id is None:
        msg = 'calendar_event: a calendar rule needs the bound project'
        raise ValueError(msg)
    if op == DURING:
        return _during(value, scope, b)
    keys = _accepted_events(op, value, scope, b)
    return (
        'EXISTS (SELECT 1 FROM membership_state m WHERE m.project_id = s.project_id '  # nosec B608  constant fragments; values are bound
        f"AND m.subject_kind = 'photo' AND m.subject_key = s.photo_key AND m.entity_key = ANY({keys}))"
    )


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family."""
    if field == 'holiday' and op == 'in':
        return _holiday(value, b)
    if field == 'calendar_event':
        return _calendar_event(op, value, scope, b)
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """No filter field belongs here: these two exist as rule fields only."""
    del f, scope, b
    return []

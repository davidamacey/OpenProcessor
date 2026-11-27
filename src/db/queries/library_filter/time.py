"""The time family: when a photo was taken, on its effective wall-clock time ``s.taken_local``.

Every condition starts with ``s.taken_local IS NOT NULL AND``: a photo with no date then tests
FALSE, never NULL, so ``NOT`` keeps it (an AND with one FALSE operand is FALSE,
https://www.postgresql.org/docs/18/functions-logical.html), and the range stays a plain comparison
the timeline index ``ix_photo_state_taken`` serves.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_filter import parse_local
from src.domain.library_rules_schema import FacetSpec, RuleFieldSpecRow


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.library_filter import BucketRange, LibraryFilterSpec

FIELDS = frozenset({'taken_from', 'taken_to', 'on_this_day'})
RULE_FIELDS = (
    RuleFieldSpecRow('taken_at', 'Date taken', 'date_range', ('between',)),
    RuleFieldSpecRow('taken_within_days', 'Taken in the last days', 'number', ('lte',)),
    RuleFieldSpecRow('on_this_day', 'On this day', 'bool', ('is',)),
    RuleFieldSpecRow('year', 'Year', 'string_list', ('in',), facet=True),
)

_DATED = 's.taken_local IS NOT NULL'
_YEAR = "date_part('year', s.taken_local)::integer::text"
FACETS = {'year': FacetSpec(_YEAR, _YEAR, '', _DATED)}


def _bound(value: Any, *, field: str, end: bool, b: Binder) -> str | None:
    if value is None or value == '':
        return None
    if not isinstance(value, str):
        msg = f'{field}: a date bound is an ISO date or local date-time string'
        raise ValueError(msg)
    stamp, is_date = parse_local(value, field=field)
    if end and is_date:
        return f's.taken_local < {b.bind(stamp + dt.timedelta(days=1), cast="timestamp")}'
    op = '<=' if end else '>='
    return f's.taken_local {op} {b.bind(stamp, cast="timestamp")}'


def taken_between(start: Any, end: Any, b: Binder, *, field: str = 'taken_at') -> str:
    """The photos taken from ``start`` to ``end`` (either may be empty); a date as ``end`` means
    the whole day, a local date-time is inclusive."""
    parts = [
        p
        for p in (
            _bound(start, field=field, end=False, b=b),
            _bound(end, field=field, end=True, b=b),
        )
        if p is not None
    ]
    if not parts:
        msg = f'{field}: give a start, an end or both'
        raise ValueError(msg)
    return ' AND '.join([_DATED, *parts])


def _the_day(scope: FilterScope, b: Binder) -> str:
    """The date the two "today" rule fields count from: the library's day bound from the scope, or the
    database's clock for a scope that is not a library's."""
    if isinstance(scope, LibraryScope) and scope.today is not None:
        return b.bind(scope.today, cast='date')
    return 'LOCALTIMESTAMP'


def _on_this_day(scope: FilterScope, b: Binder) -> str:
    today = _the_day(scope, b)
    return (
        f"{_DATED} AND date_part('month', s.taken_local) = date_part('month', {today}) "
        f"AND date_part('day', s.taken_local) = date_part('day', {today})"
    )


def _years(value: Any) -> list[int]:
    if not isinstance(value, list) or not value:
        msg = 'year: give a list of years'
        raise ValueError(msg)
    try:
        return sorted({int(str(v)) for v in value})
    except ValueError as exc:
        msg = f'year: {value!r} is not a list of years'
        raise ValueError(msg) from exc


def condition(field: str, op: str, value: Any, scope: FilterScope, b: Binder) -> str:
    """One null-free test of this family (``scope`` only carries the library's day)."""
    if field == 'taken_at' and op == 'between':
        if not isinstance(value, list) or len(value) != 2:
            msg = 'taken_at: between takes [start, end]'
            raise ValueError(msg)
        return f'({taken_between(value[0], value[1], b)})'
    if field == 'taken_within_days' and op == 'lte':
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            msg = 'taken_within_days: give a number of days, 0 or more'
            raise ValueError(msg)
        days = b.bind(int(value), cast='integer')
        since = f'CAST({_the_day(scope, b)} AS timestamp)'
        return f'({_DATED} AND s.taken_local >= {since} - make_interval(days => {days}))'
    if field == 'on_this_day' and op == 'is':
        found = _on_this_day(scope, b)
        return f'({found})' if value is True else f'(NOT ({found}))'
    if field == 'year' and op == 'in':
        years = b.bind(_years(value), cast='integer[]')
        return f"({_DATED} AND date_part('year', s.taken_local)::integer = ANY({years}))"
    msg = f'{field}: the operator {op!r} is not served'
    raise ValueError(msg)


def buckets_clause(buckets: Sequence[BucketRange], b: Binder) -> str:
    """The photos inside any of ``buckets`` (an OR of day ranges; ``undated`` is
    ``s.taken_local IS NULL``). An empty list matches nothing."""
    tests: list[str] = []
    for bucket in buckets:
        if bucket.start is None or bucket.end is None:
            tests.append('s.taken_local IS NULL')
            continue
        start = b.bind(dt.datetime.combine(bucket.start, dt.time()), cast='timestamp')
        end = b.bind(dt.datetime.combine(bucket.end, dt.time()), cast='timestamp')
        tests.append(f'(s.taken_local >= {start} AND s.taken_local < {end})')
    if not tests:
        return 'FALSE'
    return tests[0] if len(tests) == 1 else '(' + ' OR '.join(tests) + ')'


# date_trunc units of the bucket granularities (constant fragments of the bucket statements)
BUCKET_UNITS: dict[str, str] = {'year': 'year', 'month': 'month', 'day': 'day'}


def grouped_buckets_sql(where: Sequence[str], granularity: str) -> str:
    """The buckets of ``where`` at ``granularity`` in one ``GROUP BY``: the bucket start (NULL for the
    photos with no date), the photos in it and its first and last ``taken_local``."""
    trunc = f"date_trunc('{BUCKET_UNITS[granularity]}', s.taken_local)"
    return (
        f'SELECT {trunc} AS bucket, count(*) AS n, min(s.taken_local) AS first_taken, '  # nosec B608  constant fragments; values are bound
        f'max(s.taken_local) AS last_taken FROM photo_state s WHERE {" AND ".join(where)} '
        f'GROUP BY {trunc}'
    )


def bucket_bounds_sql(where: Sequence[str], granularity: str, *, starts_param: str) -> str:
    """The first and last ``taken_local`` of ``where`` inside each bucket starting at the dates
    ``:starts_param``, in one statement: per bucket a ``min``/``max`` the planner answers with one
    probe each way on the timeline index (https://www.postgresql.org/docs/18/functions-aggregate.html)."""
    unit = BUCKET_UNITS[granularity]
    inner = (
        'SELECT min(s.taken_local) AS first_taken, max(s.taken_local) AS last_taken '  # nosec B608  constant fragments; values are bound
        f'FROM photo_state s WHERE {" AND ".join(where)} AND s.taken_local >= b.bucket '
        f"AND s.taken_local < b.bucket + interval '1 {unit}'"
    )
    return (
        'SELECT b.bucket, x.first_taken, x.last_taken '  # nosec B608  constant fragments
        f'FROM unnest(CAST(:{starts_param} AS timestamp[])) AS b(bucket) CROSS JOIN LATERAL ({inner}) x'
    )


def clauses(f: LibraryFilterSpec, scope: FilterScope, b: Binder) -> list[str]:
    """The time fields of ``f``, through :func:`condition` (a filter and a rule run the same SQL)."""
    out: list[str] = []
    if f.taken_from is not None or f.taken_to is not None:
        out.append(condition('taken_at', 'between', [f.taken_from, f.taken_to], scope, b))
    if f.on_this_day is not None:
        out.append(condition('on_this_day', 'is', f.on_this_day, scope, b))
    return out

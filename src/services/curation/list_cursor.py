"""One opaque cursor for every list route, and the keyset form of a SQL page.

The cursor is URL-safe base64 of ``{"sort": <sort id>, "after": <key values>}`` plus the optional
``carry`` (what the first page counted), ``seg`` (which side of a missing-last sort the page is on)
and ``p`` (the path the first page chose). It is refused when the sort differs, so a cursor from one
order never resumes another. Every sort ends on a unique tiebreak key, so the keyset is total.

A page is one statement over the sort's own index order: ``WHERE <keyset after the cursor> ORDER BY
<keys> LIMIT n + 1`` (https://www.postgresql.org/docs/18/queries-limit.html; row-wise comparison:
https://www.postgresql.org/docs/18/functions-comparisons.html#ROW-WISE-COMPARISON). A row
comparison has one operator, so the tiebreak takes the direction of the last sort key, and a sort of
mixed directions uses the expanded form, one row comparison per run of equal directions.

A key that can be missing sorts its missing rows last in both directions, and a backward index scan
puts NULLs first, so such a sort pages in two segments: ``v`` (key present) then ``n`` (key
missing), and the cursor's ``seg`` says where to resume.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from src.domain.wire_ids import WireIdError, to_uuid, to_wire


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

Direction = Literal['asc', 'desc']
Segment = Literal['v', 'n']
ValueKind = Literal['timestamptz', 'real', 'bigint', 'uuid', 'text', 'boolean']

_SQL_TYPE: dict[str, str] = {
    'timestamptz': 'timestamptz',
    'real': 'real',
    'bigint': 'bigint',
    'uuid': 'uuid',
    'text': 'text',
    'boolean': 'boolean',
}


class CursorError(ValueError):
    """The cursor is garbage or belongs to a different sort."""


@dataclass(frozen=True)
class SortKey:
    """One key of a sort: a SQL expression over the page's aliases, the type its cursor value is
    bound with, and its direction. A nullable key sorts its missing rows last."""

    expr: str
    kind: ValueKind
    direction: Direction
    nullable: bool = False


@dataclass(frozen=True)
class SortSpec:
    """The keys of a sort, the unique tiebreak last."""

    sort_id: str
    keys: tuple[SortKey, ...]

    def __post_init__(self) -> None:
        if not self.keys:
            msg = f'sort {self.sort_id!r} has no keys'
            raise ValueError(msg)
        nullable = [i for i, k in enumerate(self.keys) if k.nullable]
        if len(nullable) > 1 or (nullable and nullable[0] == len(self.keys) - 1):
            msg = f'sort {self.sort_id!r}: one nullable key, and never the tiebreak'
            raise ValueError(msg)
        if len(self.keys) > 1 and self.keys[-1].direction != self.keys[-2].direction:
            msg = f'sort {self.sort_id!r}: the tiebreak follows the direction of the last key'
            raise ValueError(msg)

    @property
    def nullable_index(self) -> int | None:
        return next((i for i, k in enumerate(self.keys) if k.nullable), None)

    def select_list(self) -> str:
        """The keys as columns ``k0, k1, ...``: what a page selects so a row can mint a cursor."""
        return ', '.join(f'{k.expr} AS {_label(i)}' for i, k in enumerate(self.keys))


def sort_spec(
    sort_id: str,
    keys: Sequence[SortKey],
    *,
    tiebreak: str,
    tiebreak_kind: ValueKind,
    direction: Direction | None = None,
) -> SortSpec:
    """``keys`` then the unique ``tiebreak`` in the direction of the last key (``direction`` when
    the sort has no other key)."""
    if direction is None:
        if not keys:
            msg = f'sort {sort_id!r}: a sort with only the tiebreak names its direction'
            raise ValueError(msg)
        direction = keys[-1].direction
    return SortSpec(sort_id, (*keys, SortKey(tiebreak, tiebreak_kind, direction)))


def _label(index: int) -> str:
    return f'k{index}'


def encode_value(kind: ValueKind, value: Any) -> Any:
    """A key value as a JSON scalar that round-trips exactly (a timestamp keeps its microseconds)."""
    if value is None:
        return None
    if kind == 'timestamptz':
        return value.isoformat(timespec='microseconds')
    if kind == 'uuid':
        return to_wire(value)
    return value


def decode_value(kind: ValueKind, raw: Any) -> Any:
    """The typed value a cursor holds. Raises :class:`CursorError` for a value of another type."""
    if raw is None:
        return None
    try:
        if kind == 'timestamptz':
            stamp = dt.datetime.fromisoformat(raw)
            if stamp.tzinfo is None:
                msg = 'cursor time has no zone'
                raise CursorError(msg)
            return stamp
        if kind == 'uuid':
            return to_uuid(raw)
        if kind == 'real':
            return float(raw)
        if kind == 'bigint' and isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        if kind == 'text' and isinstance(raw, str):
            return raw
        if kind == 'boolean' and isinstance(raw, bool):
            return raw
    except (TypeError, ValueError, WireIdError) as exc:
        msg = 'cursor value is not one this route served'
        raise CursorError(msg) from exc
    msg = 'cursor value is not one this route served'
    raise CursorError(msg)


def encode_cursor(
    sort_id: str,
    after: list[Any],
    carry: dict[str, Any] | None = None,
    *,
    seg: Segment | None = None,
    path: str | None = None,
) -> str:
    """``carry`` is whatever the first page computed once (totals) so later pages do not recount."""
    body: dict[str, Any] = {'sort': sort_id, 'after': after}
    if carry is not None:
        body['carry'] = carry
    if seg is not None:
        body['seg'] = seg
    if path is not None:
        body['p'] = path
    return base64.urlsafe_b64encode(json.dumps(body, separators=(',', ':')).encode()).decode()


def _body(cursor: str, sort_id: str) -> dict[str, Any]:
    try:
        body = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        cursor_sort = body['sort']
        after = body['after']
    except (binascii.Error, ValueError, KeyError, TypeError) as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc
    if cursor_sort != sort_id or not isinstance(after, list):
        msg = 'cursor belongs to a different sort'
        raise CursorError(msg)
    return dict(body)


def decode_cursor(cursor: str, *, sort_id: str) -> list[Any]:
    return list(_body(cursor, sort_id)['after'])


def cursor_carry(cursor: str, *, sort_id: str) -> dict[str, Any] | None:
    """What the cursor carries from the first page, or ``None`` for a cursor minted without it
    (a locate cursor), whose page must count for itself."""
    carry = _body(cursor, sort_id).get('carry')
    return carry if isinstance(carry, dict) else None


class CursorState(NamedTuple):
    """A decoded SQL-page cursor: the typed key values, the segment, the chosen path."""

    after: list[Any]
    seg: Segment
    path: str | None


def decode_cursor_state(cursor: str, sort: SortSpec) -> CursorState:
    """The typed state of ``cursor`` for ``sort``.

    Raises :class:`CursorError` for a foreign cursor, a value of the wrong type or a segment that
    contradicts the values."""
    body = _body(cursor, sort.sort_id)
    raw = body['after']
    if len(raw) != len(sort.keys):
        msg = 'cursor belongs to a different sort'
        raise CursorError(msg)
    after = [decode_value(k.kind, v) for k, v in zip(sort.keys, raw, strict=True)]
    nullable = sort.nullable_index
    seg: Segment = 'v'
    if nullable is not None:
        seg = 'n' if after[nullable] is None else 'v'
        if body.get('seg') != seg:
            msg = 'cursor segment does not match its values'
            raise CursorError(msg)
    if any(a is None for i, a in enumerate(after) if i != nullable):
        msg = 'cursor value is missing'
        raise CursorError(msg)
    path = body.get('p')
    return CursorState(after, seg, path if isinstance(path, str) else None)


@dataclass(frozen=True)
class Keyset:
    """A WHERE fragment (empty when it constrains nothing) and the values it binds."""

    sql: str
    params: dict[str, Any]


def _placeholder(sort: SortSpec, index: int) -> str:
    return f'CAST(:ks{index} AS {_SQL_TYPE[sort.keys[index].kind]})'


def _compare(sort: SortSpec, run: Sequence[int], op: str) -> str:
    exprs = [sort.keys[i].expr for i in run]
    marks = [_placeholder(sort, i) for i in run]
    if len(run) == 1:
        return f'{exprs[0]} {op} {marks[0]}'
    return f'({", ".join(exprs)}) {op} ({", ".join(marks)})'


def _lexicographic(sort: SortSpec, indexes: Sequence[int], *, after: bool) -> str:
    """Rows strictly after (or before) the bound values over the keys ``indexes``: one row
    comparison per run of equal directions, earlier runs held equal."""
    runs: list[list[int]] = []
    for i in indexes:
        if runs and sort.keys[runs[-1][0]].direction == sort.keys[i].direction:
            runs[-1].append(i)
        else:
            runs.append([i])
    alternatives = []
    for n, run in enumerate(runs):
        descending = sort.keys[run[0]].direction == 'desc'
        op = '<' if descending == after else '>'
        held = [_compare(sort, earlier, '=') for earlier in runs[:n]]
        alternatives.append(' AND '.join([*held, _compare(sort, run, op)]))
    if len(alternatives) == 1:
        return alternatives[0]
    return '(' + ' OR '.join(f'({a})' for a in alternatives) + ')'


def _values(values: Sequence[Any], indexes: Sequence[int]) -> dict[str, Any]:
    return {f'ks{i}': values[i] for i in indexes}


def keyset_clause(sort: SortSpec, after: Sequence[Any] | None, seg: Segment = 'v') -> Keyset:
    """The rows of segment ``seg`` that sort strictly after the row holding ``after`` (typed
    values from :func:`decode_cursor_state`), or the whole segment when ``after`` is ``None``."""
    nullable = sort.nullable_index
    parts: list[str] = []
    if nullable is not None:
        marker = 'IS NOT NULL' if seg == 'v' else 'IS NULL'
        parts.append(f'{sort.keys[nullable].expr} {marker}')
    indexes = [i for i in range(len(sort.keys)) if not (seg == 'n' and i == nullable)]
    params: dict[str, Any] = {}
    if after is not None:
        parts.append(_lexicographic(sort, indexes, after=True))
        params = _values(after, indexes)
    return Keyset(' AND '.join(parts), params)


def before_clause(sort: SortSpec, values: Sequence[Any]) -> Keyset:
    """The rows that sort strictly before the row holding ``values``, across both segments:
    what a locate counts and what the cursor of the page starting at the row is read from."""
    nullable = sort.nullable_index
    every = list(range(len(sort.keys)))
    if nullable is None:
        return Keyset(_lexicographic(sort, every, after=False), _values(values, every))
    expr = sort.keys[nullable].expr
    if values[nullable] is not None:
        sql = f'{expr} IS NOT NULL AND {_lexicographic(sort, every, after=False)}'
        return Keyset(sql, _values(values, every))
    rest = [i for i in every if i != nullable]
    sql = f'({expr} IS NOT NULL OR ({expr} IS NULL AND {_lexicographic(sort, rest, after=False)}))'
    return Keyset(sql, _values(values, rest))


def order_by(sort: SortSpec, seg: Segment = 'v', *, reverse: bool = False) -> str:
    """``ORDER BY`` of segment ``seg``; ``reverse`` reads it backwards (the row before another)."""
    nullable = sort.nullable_index
    flip = {'asc': 'DESC', 'desc': 'ASC'} if reverse else {'asc': 'ASC', 'desc': 'DESC'}
    terms = [
        f'{k.expr} {flip[k.direction]}'
        for i, k in enumerate(sort.keys)
        if not (seg == 'n' and i == nullable)
    ]
    return 'ORDER BY ' + ', '.join(terms)


def cursor_for_row(
    sort: SortSpec,
    row: Mapping[str, Any],
    carry: dict[str, Any] | None = None,
    *,
    path: str | None = None,
) -> str:
    """The cursor that resumes right after ``row`` (a row that selected ``sort.select_list()``)."""
    after = [encode_value(k.kind, row[_label(i)]) for i, k in enumerate(sort.keys)]
    nullable = sort.nullable_index
    seg: Segment | None = None
    if nullable is not None:
        seg = 'n' if after[nullable] is None else 'v'
    return encode_cursor(sort.sort_id, after, carry, seg=seg, path=path)


def split_rows(
    rows: Sequence[Mapping[str, Any]],
    sort: SortSpec,
    limit: int,
    carry: dict[str, Any] | None = None,
    *,
    path: str | None = None,
) -> tuple[list[Mapping[str, Any]], str | None]:
    """The rows to serve and the cursor of the next page, or ``None`` on the last page. ``rows``
    holds up to ``limit + 1`` rows: the extra one says a next page exists."""
    kept = list(rows[:limit])
    if len(rows) > limit and kept:
        return kept, cursor_for_row(sort, kept[-1], carry, path=path)
    return kept, None


def with_tiebreak(sort: list[dict[str, Any]], tiebreak: str) -> list[dict[str, Any]]:
    """``sort`` ending on the unique ``tiebreak`` field (left alone when it already does)."""
    if sort and tiebreak in sort[-1]:
        return sort
    return [*sort, {tiebreak: {'order': 'asc'}}]


def page_body(
    body: dict[str, Any],
    *,
    sort: list[dict[str, Any]],
    tiebreak: str,
    cursor: str | None,
    sort_id: str,
    limit: int,
) -> dict[str, Any]:
    """``body`` with ``limit + 1`` rows asked for (the extra one says whether a next page exists).

    A sort that already ends on ``tiebreak`` is left as it is."""
    out = {**body, 'size': limit + 1, 'sort': with_tiebreak(sort, tiebreak)}
    if cursor is not None:
        out['search_after'] = decode_cursor(cursor, sort_id=sort_id)
    return out


def split_page(
    hits: list[dict[str, Any]], *, sort_id: str, limit: int, carry: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    """The hits to serve and the cursor of the next page, or ``None`` on the last page."""
    kept = hits[:limit]
    if len(hits) > limit and kept:
        return kept, encode_cursor(sort_id, kept[-1]['sort'], carry)
    return kept, None

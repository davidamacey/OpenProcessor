"""One opaque cursor for every list route.

The cursor is URL-safe base64 of ``{"sort": <sort id>, "after": <key values>}`` plus the optional
``carry`` (what the first page counted), ``seg`` (which side of a missing-last sort the page is on)
and ``p`` (the path the first page chose). It is refused when the sort differs, so a cursor from one
order never resumes another. ``after`` holds the key values of the last row served as JSON scalars
that round-trip exactly (a timestamp keeps its microseconds, a crop id is 32 hex digits); the
keyset WHERE that resumes after them is :mod:`src.db.queries.keyset`.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import json
from typing import TYPE_CHECKING, Any

from src.db.queries.keyset import CursorState, Segment, SortSpec, ValueKind, column_label
from src.domain.wire_ids import WireIdError, to_uuid, to_wire


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class CursorError(ValueError):
    """The cursor is garbage or belongs to a different sort."""


def encode_value(kind: ValueKind, value: Any) -> Any:
    """A key value as a JSON scalar that round-trips exactly (a timestamp keeps its microseconds)."""
    if value is None:
        return None
    if kind in ('timestamptz', 'timestamp'):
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
        if kind == 'timestamp':
            wall = dt.datetime.fromisoformat(raw)
            if wall.tzinfo is not None:
                msg = 'cursor time has a zone'
                raise CursorError(msg)
            return wall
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
    except CursorError:
        raise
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


def cursor_for_row(
    sort: SortSpec,
    row: Mapping[str, Any],
    carry: dict[str, Any] | None = None,
    *,
    path: str | None = None,
) -> str:
    """The cursor that resumes right after ``row`` (a row that selected ``sort.select_list()``)."""
    after = [encode_value(k.kind, row[column_label(i)]) for i, k in enumerate(sort.keys)]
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

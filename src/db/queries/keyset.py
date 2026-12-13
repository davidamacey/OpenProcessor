"""The keyset form of a SQL page (15b section 4): sort keys, the WHERE of the rows after (or before)
a row, and the ORDER BY of a segment.

A row comparison has one operator (https://www.postgresql.org/docs/18/functions-comparisons.html#ROW-WISE-COMPARISON),
so the tiebreak takes the direction of the last sort key unless the sort asks for the opposite
(an index whose last column runs the other way), and a sort of mixed directions uses the
expanded form, one row comparison per run of equal directions. A key that can be missing sorts its
missing rows last in both directions, and a backward index scan puts NULLs first, so such a sort
pages in two segments: ``v`` (key present) then ``n`` (key missing).

The cursor that carries these values between requests is :mod:`src.services.curation.list_cursor`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple


if TYPE_CHECKING:
    from collections.abc import Sequence

Direction = Literal['asc', 'desc']
Segment = Literal['v', 'n']
ValueKind = Literal[
    'timestamptz', 'timestamp', 'real', 'double', 'bigint', 'uuid', 'text', 'boolean'
]

_SQL_TYPE: dict[str, str] = {
    'timestamptz': 'timestamptz',
    'timestamp': 'timestamp',
    'real': 'real',
    'double': 'double precision',
    'bigint': 'bigint',
    'uuid': 'uuid',
    'text': 'text',
    'boolean': 'boolean',
}


@dataclass(frozen=True)
class SortKey:
    """One key of a sort: a SQL expression over the page's aliases, the type its cursor value is
    bound with, and its direction. A nullable key sorts its missing rows last. ``nulls_first``
    says the index serving the sort stores a missing key first in the key's own direction (the
    timeline index read backwards): only the planner's matching of an ORDER BY to the index reads it,
    never the row order, because the present rows are a segment of their own."""

    expr: str
    kind: ValueKind
    direction: Direction
    nullable: bool = False
    nulls_first: bool = False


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

    @property
    def nullable_index(self) -> int | None:
        return next((i for i, k in enumerate(self.keys) if k.nullable), None)

    def select_list(self) -> str:
        """The keys as columns ``k0, k1, ...``: what a page selects so a row can mint a cursor."""
        return ', '.join(f'{k.expr} AS {column_label(i)}' for i, k in enumerate(self.keys))


def sort_spec(
    sort_id: str,
    keys: Sequence[SortKey],
    *,
    tiebreak: str,
    tiebreak_kind: ValueKind,
    direction: Direction | None = None,
    opposite: bool = False,
) -> SortSpec:
    """``keys`` then the unique ``tiebreak`` in the direction of the last key (``direction`` when
    the sort has no other key), or against it when ``opposite``: the order of an index whose last
    column runs the other way (``ix_item_state_detector_confidence``), read by the expanded form."""
    if direction is None:
        if not keys:
            msg = f'sort {sort_id!r}: a sort with only the tiebreak names its direction'
            raise ValueError(msg)
        direction = keys[-1].direction
    if opposite:
        direction = 'asc' if direction == 'desc' else 'desc'
    return SortSpec(sort_id, (*keys, SortKey(tiebreak, tiebreak_kind, direction)))


def column_label(index: int) -> str:
    return f'k{index}'


class CursorState(NamedTuple):
    """A decoded SQL-page cursor: the typed key values, the segment, the chosen path."""

    after: list[Any]
    seg: Segment
    path: str | None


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


def range_after(leading: Sequence[tuple[str, str]], last: tuple[str, str]) -> str:
    """The rows after a cursor over an index's own columns, as ``a >= :a AND (a > :a OR b > :b)``: the
    first condition is the index's range, the second the exact position inside it, so the planner reads
    an index condition where a row comparison over the same columns is a filter under row-level
    security (``docs/performance/rls_and_query_plans.md``). Each column is an ``(expression,
    placeholder)`` pair, the placeholder any SQL expression of a bound value; ``leading`` are the
    columns compared as one row, ``last`` the column that breaks the tie. Ascending order only."""
    if not leading:
        msg = 'a range keyset needs at least one leading column'
        raise ValueError(msg)
    exprs = ', '.join(e for e, _ in leading)
    marks = ', '.join(m for _, m in leading)
    if len(leading) > 1:
        exprs, marks = f'({exprs})', f'({marks})'
    tie_expr, tie_mark = last
    return f'{exprs} >= {marks} AND ({exprs} > {marks} OR {tie_expr} > {tie_mark})'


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


def before_segments(sort: SortSpec, values: Sequence[Any]) -> list[tuple[Segment, Keyset]]:
    """The one-segment reads that find the row right before the row holding ``values``, nearest
    segment first: read each with ``order_terms(sort, seg, reverse=True)`` and ``LIMIT 1`` and take
    the first row found.

    A row with its key present is preceded within ``v`` only. A row with its key missing is
    preceded by a missing-key row of ``n`` when one sorts before it, else by the last row of ``v``
    (the whole segment read backwards). Each read bounds one segment in its WHERE and orders by the
    index's own columns, so it walks the index with no sort."""
    nullable = sort.nullable_index
    every = list(range(len(sort.keys)))
    if nullable is None or values[nullable] is not None:
        return [('v', before_clause(sort, values))]
    expr = sort.keys[nullable].expr
    rest = [i for i in every if i != nullable]
    inside = Keyset(
        f'{expr} IS NULL AND {_lexicographic(sort, rest, after=False)}', _values(values, rest)
    )
    return [('n', inside), ('v', Keyset(f'{expr} IS NOT NULL', {}))]


def order_terms(
    sort: SortSpec, seg: Segment = 'v', *, reverse: bool = False, labelled: bool = False
) -> str:
    """The ordering of segment ``seg`` without its keyword; ``reverse`` reads it backwards (the
    row before another); ``labelled`` orders by the page's ``k0, k1, ...`` columns. It orders one
    segment, in the column order of the index, so it carries no NULL expression: a query that
    reads across segments reads each one on its own (:func:`before_segments`)."""
    nullable = sort.nullable_index
    flip = {'asc': 'DESC', 'desc': 'ASC'} if reverse else {'asc': 'ASC', 'desc': 'DESC'}
    return ', '.join(
        f'{column_label(i) if labelled else k.expr} {flip[k.direction]}'
        for i, k in enumerate(sort.keys)
        if not (seg == 'n' and i == nullable)
    )


def order_by(sort: SortSpec, seg: Segment = 'v', *, reverse: bool = False) -> str:
    """``ORDER BY`` of segment ``seg``."""
    return 'ORDER BY ' + order_terms(sort, seg, reverse=reverse)


__all__ = [
    'CursorState',
    'Direction',
    'Keyset',
    'Segment',
    'SortKey',
    'SortSpec',
    'ValueKind',
    'before_clause',
    'before_segments',
    'column_label',
    'keyset_clause',
    'order_by',
    'order_terms',
    'range_after',
    'sort_spec',
]

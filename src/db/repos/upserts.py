"""``INSERT ... ON CONFLICT DO UPDATE ... WHERE row IS DISTINCT FROM`` for the record tables.

The one statement shape every result and state writer uses (15a section 1, "Updated rows"): a row
that already holds the same values writes no tuple, so a re-run or a fold that changes nothing leaves
the table, its indexes and its HOT chain alone. PostgreSQL 18 INSERT: "ON CONFLICT DO UPDATE ... The
optional WHERE clause ... only rows for which the condition returns true will be updated"
(https://www.postgresql.org/docs/18/sql-insert.html); ``IS DISTINCT FROM`` treats NULLs as equal
(https://www.postgresql.org/docs/18/functions-comparison.html). :func:`upsert_distinct` sends multi-row ``VALUES`` in chunks that stay under the 65,535-parameter limit of
the wire protocol; :func:`upsert_returning` sends its rows as one JSON parameter to ``jsonb_to_recordset``
(PostgreSQL 18, JSON functions, https://www.postgresql.org/docs/18/functions-json.html), so one statement
text, compiled once into SQLAlchemy's cache (https://docs.sqlalchemy.org/en/20/core/connections.html,
"SQL Compilation Caching"), serves every chunk. The count is the INSERT command tag's, asked
for with ``preserve_rowcount`` (https://docs.sqlalchemy.org/en/21/core/connections.html, ``Connection.execution_options``
and ``rows_affected(CursorResult)``; https://www.postgresql.org/docs/18/sql-insert.html, "Outputs").
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy import (
    ARRAY,
    Text,
    any_,
    bindparam,
    cast as sql_cast,
    column,
    func,
    literal_column,
    select,
    tuple_,
)
from sqlalchemy.dialects.postgresql import JSONB, insert as pg_insert

from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.elements import ColumnElement

PARAMETER_BUDGET = 30_000
"""Parameters per ``upsert_distinct`` statement: a budget under the limit of ``src.db.params`` that the
offline tests lower to force chunking."""
RETURNING_CHUNK = 5_000
"""Rows per :func:`upsert_returning` statement: bounds one JSON parameter (about 2 MB for a 50-column row)."""
Row = Mapping[str, Any]


class RowShapeError(ValueError):
    """Rows of one statement that do not share their columns, or lack a key column."""


def any_of(column: Any, values: Iterable[Any]) -> ColumnElement[bool]:
    """``column = ANY(:array)``: one parameter however many values (an ``IN`` list would use one
    parameter per value and meet the 65,535 limit)."""
    return cast(
        'ColumnElement[bool]',
        column == any_(bindparam(None, list(values), type_=ARRAY(column.type))),
    )


def _distinct(cols: Sequence[Any], new: Sequence[Any]) -> ColumnElement[bool]:
    if len(cols) == 1:
        return cast('ColumnElement[bool]', cols[0].is_distinct_from(new[0]))
    return tuple_(*cols).is_distinct_from(tuple_(*new))


def fill_template(template: str, **names: str) -> str:
    """Replace ``@NAME@`` in a constant SQL template by a constant name or list (never input)."""
    for name, value in names.items():
        template = template.replace(f'@{name}@', value)
    return template


def dedupe(rows: Sequence[Row], key: Sequence[str]) -> list[Row]:
    """The last row per key: ``ON CONFLICT DO UPDATE`` cannot touch one row twice in a statement."""
    last: dict[tuple[Any, ...], Row] = {}
    for row in rows:
        last[tuple(row[k] for k in key)] = row
    return list(last.values())


def _shape(model: Any, rows: Sequence[Row], key: Sequence[str]) -> list[str]:
    """The columns every row shares; a row that differs, or lacks a key column, is refused."""
    columns = list(rows[0])
    missing = [k for k in key if k not in columns]
    if missing:
        raise RowShapeError(f'{model.__tablename__}: rows lack key columns {missing}')
    if any(list(r) != columns for r in rows):
        raise RowShapeError(f'{model.__tablename__}: rows do not share their columns')
    return columns


def _statements(
    model: Any,
    rows: Sequence[Row],
    *,
    key: Sequence[str],
    no_compare: Sequence[str],
    set_extra: Mapping[str, Any] | None,
    guard: Callable[[Any, Any], ColumnElement[bool]] | None,
) -> Iterator[Any]:
    """One ``INSERT ... ON CONFLICT DO UPDATE ... WHERE`` per parameter-budget chunk of ``rows``."""
    columns = _shape(model, rows, key)
    table = model.__table__
    body = [c for c in columns if c not in key]
    compared = [c for c in body if c not in no_compare]
    chunk = max(1, PARAMETER_BUDGET // len(columns))
    for start in range(0, len(rows), chunk):
        insert = pg_insert(table).values(
            [dict(r) for r in dedupe(rows[start : start + chunk], key)]
        )
        if not body:
            yield insert.on_conflict_do_nothing(index_elements=list(key))
            continue
        where = _distinct([table.c[c] for c in compared], [insert.excluded[c] for c in compared])
        if guard is not None:
            where = where & guard(table, insert.excluded)
        assignments: dict[str, Any] = {c: insert.excluded[c] for c in body}
        assignments.update(set_extra or {})
        yield insert.on_conflict_do_update(index_elements=list(key), set_=assignments, where=where)


async def upsert_distinct(
    session: AsyncSession,
    model: Any,
    rows: Sequence[Row],
    *,
    key: Sequence[str],
    no_compare: Sequence[str] = (),
    set_extra: Mapping[str, Any] | None = None,
    guard: Callable[[Any, Any], ColumnElement[bool]] | None = None,
) -> int:
    """Insert the rows; where the key exists, update it only when a value differs.

    ``no_compare`` columns are written with the row but do not decide whether it differs (a
    timestamp that moves only with another column). ``set_extra`` adds assignments to the update
    only (``{'updated_at': func.now()}``). ``guard(table, excluded)`` adds a condition the update
    must also meet. Returns the rows inserted or updated.
    """
    if not rows:
        return 0
    written = 0
    for statement in _statements(
        model, rows, key=key, no_compare=no_compare, set_extra=set_extra, guard=guard
    ):
        # SQLAlchemy keeps ``rowcount`` for UPDATE and DELETE only: an INSERT reports -1 unless the
        # statement sets ``preserve_rowcount`` (rows_affected(CursorResult), Connection.execution_options).
        # PostgreSQL's INSERT command tag counts rows inserted or updated, not the rows the
        # ``WHERE ... IS DISTINCT FROM`` skipped (INSERT, "Outputs"): one statement, an exact count.
        result = await session.execute(statement.execution_options(preserve_rowcount=True))
        written += rows_affected(result)
    return written


def _json_value(value: Any) -> Any:
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, dt.datetime):
        return value.isoformat()
    raise TypeError(f'cannot send {type(value).__name__} in a JSON row')


def returning_statement(
    model: Any,
    columns: Sequence[str],
    *,
    key: Sequence[str],
    no_compare: Sequence[str],
    returning: Mapping[str, str],
) -> Any:
    """``INSERT ... SELECT FROM jsonb_to_recordset(CAST(:rows AS jsonb)) ... ON CONFLICT ... RETURNING``.

    The statement text depends on the table and the columns only, never on the number of rows, so
    SQLAlchemy compiles it once and its compiled cache (``Engine`` ``query_cache_size``) serves every
    chunk, and the driver sends one short text with one parameter. A multi-row ``VALUES`` list grows
    with the rows: it is compiled and split again for every chunk of a different size.
    ``jsonb_to_recordset`` with a column definition list gives each column its own type, arrays
    included (``unnest`` of a two-dimensional array would flatten a ``real[]`` column); a JSON array
    becomes a PostgreSQL array when the column is one. Columns the rows omit keep their defaults.
    """
    table = model.__table__
    body = [c for c in columns if c not in key]
    compared = [c for c in body if c not in no_compare]
    source = (
        func.jsonb_to_recordset(sql_cast(bindparam('rows', type_=Text()), JSONB()))
        .table_valued(*[column(c, table.c[c].type) for c in columns])
        .render_derived(with_types=True)
    )
    insert = pg_insert(table).from_select(list(columns), select(*source.c))
    if not body:
        statement = insert.on_conflict_do_nothing(index_elements=list(key))
    else:
        where = _distinct([table.c[c] for c in compared], [insert.excluded[c] for c in compared])
        statement = insert.on_conflict_do_update(
            index_elements=list(key),
            set_={c: insert.excluded[c] for c in body},
            where=where,
        )
    return statement.returning(
        *[literal_column(expression).label(label) for label, expression in returning.items()]
    )


async def upsert_returning(
    session: AsyncSession,
    model: Any,
    rows: Sequence[Row],
    *,
    key: Sequence[str],
    returning: Mapping[str, str],
    no_compare: Sequence[str] = (),
) -> list[Any]:
    """:func:`upsert_distinct` that answers the rows it wrote, with the expressions in ``returning``.

    ``returning`` maps an output label to a SQL expression over the pseudo-rows ``old`` and ``new``
    (``{'o_class_id': 'old.class_id', 'n_class_id': 'new.class_id'}``). PostgreSQL 18 ``RETURNING``
    reads both: ``old`` is NULL for an inserted row, and a row the ``IS DISTINCT FROM`` guard leaves
    alone is not returned (https://www.postgresql.org/docs/18/dml-returning.html). Aliases are
    required: two output columns of one name cannot both be read back by name. The rows come back in
    the order they were given (a repeated key answers once, the last row at the first one's place).
    """
    if not rows:
        return []
    columns = _shape(model, rows, key)
    statement = returning_statement(
        model, columns, key=key, no_compare=no_compare, returning=returning
    )
    out: list[Any] = []
    for start in range(0, len(rows), RETURNING_CHUNK):
        chunk = dedupe(rows[start : start + RETURNING_CHUNK], key)
        payload = json.dumps(chunk, default=_json_value, allow_nan=False, separators=(',', ':'))
        out.extend((await session.execute(statement, {'rows': payload})).all())
    return out

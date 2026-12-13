"""How many rows one statement may carry.

The PostgreSQL wire protocol carries the number of parameter values of a ``Bind`` message in a
16-bit count (https://www.postgresql.org/docs/18/protocol-message-formats.html), so one statement
binds at most 65,535 parameters. A multi-row ``VALUES`` statement spends one parameter per column
per row, so its row count is ``PARAM_LIMIT // columns``. A site sends its rows through
:func:`chunked`, or reads the size from :func:`rows_per_statement`, and keeps no constant of its own
for the limit.

A size that is not about the limit (rows per transaction, rows per round trip of a job) is a work
unit: it keeps a named constant with its reason, and ``cap`` lets a statement that also has a work
unit stay under it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

PARAM_LIMIT = 65_535
"""Bind parameters in one statement."""


def rows_per_statement(columns: int, cap: int | None = None) -> int:
    """The rows one statement of ``columns`` bind parameters per row can carry, at most ``cap``."""
    if columns < 1:
        msg = f'a statement binds at least one parameter per row, got {columns} columns'
        raise ValueError(msg)
    if cap is not None and cap < 1:
        msg = f'a statement carries at least one row, got a cap of {cap}'
        raise ValueError(msg)
    fit = PARAM_LIMIT // columns
    if fit < 1:
        msg = f'{columns} columns exceed the {PARAM_LIMIT} parameter limit of one row'
        raise ValueError(msg)
    return fit if cap is None else min(fit, cap)


def chunked[T](items: Sequence[T], columns: int, cap: int | None = None) -> Iterator[list[T]]:
    """``items`` in order, in slices that fit one statement of ``columns`` parameters per row."""
    size = rows_per_statement(columns, cap)
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def chunked_rows[T: Mapping[str, object]](
    rows: Sequence[T], cap: int | None = None
) -> Iterator[list[T]]:
    """:func:`chunked` for rows that are mappings of one shape: each binds one parameter per key
    of the first row (a ``VALUES`` list needs every row to share its keys)."""
    if rows:
        yield from chunked(rows, len(rows[0]), cap)

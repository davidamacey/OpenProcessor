"""The rows a DML statement changed.

``Session.execute`` is typed to return ``Result``, which has no ``rowcount``; the object that comes back
for an INSERT, UPDATE or DELETE is a ``CursorResult``, whose ``rowcount`` is the number of rows matched
(https://docs.sqlalchemy.org/en/21/core/connections.html#sqlalchemy.engine.CursorResult.rowcount). This
is the one place that reads it, so a repository neither silences mypy nor falls back to zero when the
result is not what it expects. An INSERT reports ``-1`` unless the statement carries
``execution_options(preserve_rowcount=True)``; the statements that need the count set it themselves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from sqlalchemy.engine import Result


def rows_affected(result: Result[Any]) -> int:
    """``result.rowcount`` of a DML statement; refuses a result that has none (a SELECT's cursor result
    still has one, so the check is on the attribute, which lets the offline fakes of the repository tests
    stand in for a ``CursorResult``)."""
    count = getattr(result, 'rowcount', None)
    if not isinstance(count, int):
        msg = f'rowcount needs the result of a DML statement, got {type(result).__name__}'
        raise TypeError(msg)
    return count

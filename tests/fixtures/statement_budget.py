"""Statement counts of a block, and the check that a route's count does not grow with its rows.

A request that runs one statement per row (an N+1) costs more as the page grows; a request that reads by
set costs the same at any size. ``count_at_two_sizes`` runs one call at a small and at a large size and
fails unless both made the same number of statements, within a registered budget.

Two numbers per run, both from SQLAlchemy's engine events
(https://docs.sqlalchemy.org/en/20/core/events.html): *logical* statements (``before_execute``: one per
``Connection.execute``), and *cursor* executions (``before_cursor_execute``: one per DBAPI call, where
``insertmanyvalues`` may split one logical insert into several batches, so sizes must stay below its
page size, ``insertmanyvalues_page_size``, 1,000 rows by default). The statements that only bind the
transaction's settings (the scope preamble every project transaction begins with) are counted in a
number of their own, so a route's budget is its reads and writes.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import event


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator


def binds_settings(statement: str) -> bool:
    """Whether a captured statement only binds the transaction's settings (``op_bind_scope``, which every
    scoped transaction begins with, or a ``set_config``) rather than reading a table."""
    return 'op_bind_scope(' in statement or 'set_config' in statement


@dataclass(frozen=True)
class Counts:
    logical: int
    cursor: int
    preamble: int


class StatementBudgetError(AssertionError):
    """A call made more statements than its budget, or a different number at two sizes."""


@contextmanager
def count_statements(engine: Any) -> Iterator[Callable[[], Counts]]:
    """Count the statements ``engine`` (a sync or async engine) runs inside the block; the yielded
    function reads the counts so far."""
    target = getattr(engine, 'sync_engine', engine)
    logical = cursor = preamble = 0

    def on_logical(_conn: Any, clauseelement: Any, _multi: Any, _params: Any, _opts: Any) -> None:
        nonlocal logical
        if binds_settings(str(clauseelement)):
            return
        logical += 1

    def on_cursor(_c: Any, _cur: Any, statement: str, _p: Any, _ctx: Any, _many: Any) -> None:
        nonlocal cursor, preamble
        if binds_settings(statement):
            preamble += 1
        else:
            cursor += 1

    event.listen(target, 'before_execute', on_logical)
    event.listen(target, 'before_cursor_execute', on_cursor)
    try:
        yield lambda: Counts(logical, cursor, preamble)
    finally:
        event.remove(target, 'before_execute', on_logical)
        event.remove(target, 'before_cursor_execute', on_cursor)


async def count_at_two_sizes(
    engine: Any,
    call: Callable[[int], Awaitable[object]],
    *,
    budget: int,
    preamble_budget: int | None = None,
    small: int = 10,
    large: int = 200,
) -> Counts:
    """Run ``call(size)`` at ``small`` and ``large`` rows and return the counts of the large run.

    Fails when the logical or the cursor count differs between the sizes, or either exceeds ``budget``
    (the preamble is checked against ``preamble_budget`` when given)."""
    runs: dict[int, Counts] = {}
    for size in (small, large):
        with count_statements(engine) as read:
            await call(size)
        runs[size] = read()
    a, b = runs[small], runs[large]
    if (a.logical, a.cursor) != (b.logical, b.cursor):
        raise StatementBudgetError(
            f'statements grow with rows: {a.logical} logical / {a.cursor} cursor at {small}, '
            f'{b.logical} / {b.cursor} at {large}'
        )
    if max(b.logical, b.cursor) > budget:
        raise StatementBudgetError(
            f'{b.logical} logical / {b.cursor} cursor statements, budget {budget}'
        )
    if preamble_budget is not None and b.preamble > preamble_budget:
        raise StatementBudgetError(f'{b.preamble} preamble statements, budget {preamble_budget}')
    return b

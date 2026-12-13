"""fixtures/statement_budget.py: the count of statements does not grow with the rows of a page."""

from __future__ import annotations

import pytest
from fixtures.statement_budget import StatementBudgetError, count_at_two_sizes, count_statements
from sqlalchemy import Engine, create_engine, text


@pytest.fixture
def engine() -> Engine:
    eng = create_engine('sqlite://')
    with eng.begin() as conn:
        conn.execute(text('CREATE TABLE t (id INTEGER PRIMARY KEY)'))
    return eng


async def _by_set(engine: Engine, size: int) -> None:
    with engine.connect() as conn:
        conn.execute(text("SELECT 'op_bind_scope('"))
        conn.execute(text('SELECT id FROM t LIMIT :n'), {'n': size})


async def _one_per_row(engine: Engine, size: int) -> None:
    with engine.connect() as conn:
        for key in range(size):
            conn.execute(text('SELECT id FROM t WHERE id = :k'), {'k': key})


@pytest.mark.asyncio
async def test_a_read_by_set_has_the_same_count_at_both_sizes(engine: Engine) -> None:
    counts = await count_at_two_sizes(engine, lambda n: _by_set(engine, n), budget=1)
    assert (counts.logical, counts.cursor) == (1, 1)


@pytest.mark.asyncio
async def test_the_scope_preamble_is_counted_in_its_own_number(engine: Engine) -> None:
    counts = await count_at_two_sizes(
        engine, lambda n: _by_set(engine, n), budget=1, preamble_budget=1
    )
    assert counts.preamble == 1
    with pytest.raises(StatementBudgetError, match='preamble'):
        await count_at_two_sizes(engine, lambda n: _by_set(engine, n), budget=1, preamble_budget=0)


@pytest.mark.asyncio
async def test_one_statement_per_row_fails(engine: Engine) -> None:
    with pytest.raises(StatementBudgetError, match='grow with rows'):
        await count_at_two_sizes(engine, lambda n: _one_per_row(engine, n), budget=500)


@pytest.mark.asyncio
async def test_a_count_over_the_budget_fails(engine: Engine) -> None:
    with pytest.raises(StatementBudgetError, match='budget 0'):
        await count_at_two_sizes(engine, lambda n: _by_set(engine, n), budget=0)


def test_the_listeners_are_removed_after_the_block(engine: Engine) -> None:
    with count_statements(engine) as read, engine.connect() as conn:
        conn.execute(text('SELECT 1'))
    first = read()
    with engine.connect() as conn:
        conn.execute(text('SELECT 1'))
    assert read() == first

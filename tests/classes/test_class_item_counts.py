"""``class_item_counts`` reads the summary view three times, as 15b P3 gives the statement."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.db.repos.classes import ClassItemCounts, class_item_counts
from tests._fake_args import fake_session


class _Session:
    """Answers each statement with the next number and keeps the compiled text."""

    def __init__(self, numbers: list[int]) -> None:
        self.numbers = list(numbers)
        self.sent: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.sent.append((str(statement.compile(dialect=postgresql.dialect())), params))
        number = self.numbers.pop(0)

        class _Result:
            def scalar_one(self) -> int:
                return number

        return _Result()


@pytest.mark.asyncio
async def test_the_counts_are_the_holdout_the_relabelled_and_the_validated_items() -> None:
    project = uuid.uuid4()
    session = _Session([2, 7, 3])

    counts = await class_item_counts(fake_session(session), project, 5)

    assert counts == ClassItemCounts(holdout=2, relabel=7, validated=3)
    assert counts.total == 9
    assert [params for _, params in session.sent] == [{'p': project, 'c': 5}] * 3
    base = 'SELECT coalesce(sum(n), 0) FROM sum_items_now WHERE project_id = :p AND class_id = :c'
    assert [sql.replace('%(p)s', ':p').replace('%(c)s', ':c') for sql, _ in session.sent] == [
        f'{base} AND holdout',
        f'{base} AND NOT holdout',
        f'{base} AND class_validated AND NOT holdout',
    ]

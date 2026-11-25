"""The daily budget of new memories counts the machine's own kinds only (statement ``created_since``).

A person's own memory (kind ``prompt``) must not use a slot of the nightly build, and a period memory has its
own cap. The statement is read from the text the repository sends; the database test of the same rule is
``test_a_memory_of_words_does_not_use_a_slot_of_the_nights_new_memories`` in
``tests/library/test_memory_prompt_db.py``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

from src.db.repos import library_memory_writes as writes


class _Result:
    def scalar_one(self) -> int:
        return 0


class _Session:
    def __init__(self) -> None:
        self.sql = ''

    async def execute(self, statement: Any, _params: Any = None) -> _Result:
        self.sql = str(statement)
        return _Result()


def test_the_budget_does_not_count_a_period_or_a_prompt_memory() -> None:
    session = _Session()
    asyncio.run(
        writes.created_since(
            session,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        )
    )
    assert "d.kind NOT IN ('period', 'prompt')" in session.sql

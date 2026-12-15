"""A created output never shows a photo a memory may not hold: the timeline and the render keep a photo
only when the one eligibility of the memories engine passes it (``memories/eligibility.py``). They add no
second rule set: the statement is the engine's conjuncts, bound to the photos of the timeline. The
scenarios with a database (a receipt, an archived, trashed or hidden photo left out of the served
timeline and of the render) are in ``tests/library/test_timeline_routes.py`` and
``tests/library/test_memory_eligibility_db.py``."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from _eligibility_build import build

from src.db.queries.library_filter.meanings import UTILITY_SQL
from src.db.repos import library_memory_reads as reads
from src.services.library import timelines
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.UUID(int=3)


class FakeSession:
    """Stands for the database: records the statement and answers the keys it was told to."""

    def __init__(self, answer: list[int]) -> None:
        self.answer = answer
        self.statements: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.statements.append((str(statement), params))
        keys = self.answer

        class Rows:
            def scalars(self) -> list[int]:
                return keys

        return Rows()


def test_the_timeline_passes_the_engines_conjuncts_to_the_statement() -> None:
    e = Eligibility(('s.first_rule', 's.second_rule'), {'xe_1': 7})
    session = FakeSession([1, 4])
    kept = asyncio.run(
        timelines.eligible_photo_keys(fake_session(session), PROJECT, e, [4, 3, 2, 1, 1])
    )
    assert kept == {1, 4}
    ((sql, params),) = session.statements
    assert 'AND s.first_rule AND s.second_rule' in sql
    assert params['xe_1'] == 7
    assert params['keys'] == [1, 2, 3, 4]
    assert params['project'] == PROJECT


def test_no_photo_asks_no_question() -> None:
    session = FakeSession([])
    assert asyncio.run(reads.eligible_among(fake_session(session), PROJECT, [], (), {})) == set()
    assert session.statements == []


def test_the_statement_holds_the_utility_archive_stack_and_blur_rules_of_the_memories_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = build(monkeypatch, on=True)
    session = FakeSession([])
    asyncio.run(timelines.eligible_photo_keys(fake_session(session), PROJECT, e, [1, 2]))
    ((sql, _params),) = session.statements
    assert UTILITY_SQL in sql
    assert 'NOT s.archived' in sql
    assert 's.taken_local IS NOT NULL' in sql
    assert 'photo_signals' in sql
    assert 'analysis_ledger' in sql


def test_the_timeline_module_has_no_rule_set_of_its_own() -> None:
    assert not hasattr(timelines, 'created_photo_keys')
    assert not hasattr(timelines, 'query')


def test_read_as_a_memorys_members_a_photo_a_person_added_is_judged_by_the_shorter_rule() -> None:
    e = Eligibility(('s.first_rule',), {}, where_added=('s.shown',))
    session = FakeSession([1])
    asyncio.run(timelines.eligible_photo_keys(fake_session(session), PROJECT, e, [1, 2], 9))
    ((sql, params),) = session.statements
    assert 'LEFT JOIN membership_state m ON m.entity_key = :memory_key' in sql
    assert "m.source = 'human' AND s.shown" in sql
    assert "m.source IS DISTINCT FROM 'human' AND s.first_rule" in sql
    assert params['memory_key'] == 9

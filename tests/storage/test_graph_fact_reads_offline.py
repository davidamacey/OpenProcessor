"""The reads behind the served graph facts, read as SQL with no database: the rules of ``knowledge_graph_plan.md``
section 11 (rule 2) are in the statements, and a read is bounded. The plans are ``tests/db/test_graph_fact_plans.py``
(pending the wave run)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, cast

import pytest
from _fakes import FakeResult, FakeSession, Row

from src.db.repos import graph_fact_reads as reads


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.asyncio

PROJECT = uuid.uuid4()


def _db(session: FakeSession) -> AsyncSession:
    return cast('AsyncSession', session)


async def test_often_with_leaves_out_excluded_merged_and_hidden_persons_and_is_bounded() -> None:
    other = uuid.uuid4()
    session = FakeSession(FakeResult([Row(person_id=other, name='Bea', n_days=4, last_at=None)]))
    found = await reads.often_with(_db(session), PROJECT, 5, {9, 3}, 6)
    sql = session.sql()
    assert "r.relation = 'with'" in sql
    assert 'es.merged_into IS NULL AND NOT es.hidden' in sql
    assert 'r.dst_key <> ALL' in sql
    assert 'LIMIT' in sql
    assert session.calls[0][1] == {'p': PROJECT, 'person': 5, 'excluded': [3, 9], 'n': 6}
    assert found == [reads.OftenWith(other, 'Bea', 4, None)]


async def test_the_groups_of_a_person_drop_a_group_with_an_excluded_member() -> None:
    group = uuid.uuid4()
    session = FakeSession(FakeResult([Row(group_key=7, group_id=group, n_days=12)]))
    found = await reads.groups_of_person(_db(session), PROJECT, 5, {9}, 10)
    sql = session.sql()
    assert "m.relation = 'member'" in sql
    assert 'm.dst_key = ANY' in sql
    assert session.calls[0][1]['excluded'] == [9]
    assert found == [reads.PersonGroup(7, group, 12)]


async def test_a_read_by_set_refuses_more_than_its_bound_and_asks_nothing_of_nothing() -> None:
    session = FakeSession()
    assert await reads.group_members(_db(session), PROJECT, []) == []
    assert await reads.entity_labels(_db(session), PROJECT, []) == []
    assert session.calls == []
    with pytest.raises(ValueError, match='at most'):
        await reads.group_members(_db(session), PROJECT, list(range(reads.MAX_KEYS + 1)))
    with pytest.raises(ValueError, match='at most'):
        await reads.entity_labels(_db(session), PROJECT, list(range(reads.MAX_KEYS + 1)))

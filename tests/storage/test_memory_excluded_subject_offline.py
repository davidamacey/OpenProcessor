"""A memory about an excluded person, or about a group with an excluded member, is neither listed, counted nor picked
(``knowledge_graph_plan.md`` section 11, rule 3): the one anti-join is in every list and pick statement. Read as SQL
with no database; the plans are ``tests/db/test_memory_plans.py`` and ``tests/db/test_memories8_plans.py``
(pending the wave run)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, cast

import pytest
from _fakes import FakeResult, FakeSession

from src.db.repos import (
    library_memory_views as views,
    memory_surfaced as picks,
    memory_timeline_reads as timeline_reads,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.asyncio


class _NoRow(FakeResult):
    def one_or_none(self) -> None:
        return None


PROJECT = uuid.uuid4()
ABOUT = "a.relation = 'about' AND a.src_key = d.entity_key"
MEMBER = "g.relation = 'member' AND g.src_key = a.dst_key"


def _db(session: FakeSession) -> AsyncSession:
    return cast('AsyncSession', session)


def _anti_joined(session: FakeSession, call: int = 0) -> None:
    sql = session.sql(call)
    assert ABOUT in sql
    assert MEMBER in sql, 'a group with an excluded member is as excluded as the member'
    assert session.calls[call][1]['excluded_persons'] == [3, 8]


async def test_the_list_page_leaves_out_what_is_about_an_excluded_person() -> None:
    session = FakeSession(FakeResult([]))
    await views.list_page(
        _db(session),
        PROJECT,
        state=None,
        kind=None,
        stage='ready',
        after=None,
        limit=51,
        excluded={8, 3},
    )
    _anti_joined(session)


async def test_the_total_and_the_kind_counts_leave_them_out_too() -> None:
    session = FakeSession(FakeResult([0]), FakeResult([]))
    await views.total(
        _db(session),
        PROJECT,
        state=None,
        kind=None,
        stage='ready',
        where=('s.x',),
        params={},
        excluded=[8, 3],
    )
    await views.kind_counts(
        _db(session), PROJECT, state=None, stage='ready', where=('s.x',), params={}, excluded=[8, 3]
    )
    _anti_joined(session, 0)
    _anti_joined(session, 1)


async def test_the_daily_pick_leaves_them_out() -> None:
    session = FakeSession(FakeResult([]))
    await picks.candidate_page(
        _db(session),
        PROJECT,
        excluded=[1],
        excluded_persons={3, 8},
        where=('s.x',),
        params={},
        after=None,
    )
    _anti_joined(session)


async def test_no_excluded_person_is_an_empty_set_not_a_missing_value() -> None:
    session = FakeSession(FakeResult([]))
    await views.list_page(
        _db(session),
        PROJECT,
        state=None,
        kind=None,
        stage='ready',
        after=None,
        limit=1,
        excluded=(),
    )
    assert session.calls[0][1]['excluded_persons'] == []


async def test_a_memory_read_by_its_id_is_left_out_by_the_same_anti_join() -> None:
    session = FakeSession(_NoRow([]))
    assert await views.memory_row(_db(session), PROJECT, uuid.uuid4(), {8, 3}) is None
    _anti_joined(session)


async def test_the_timeline_read_of_a_memory_by_its_id_is_left_out_by_it_too() -> None:
    session = FakeSession(_NoRow([]))
    assert await timeline_reads.memory_row(_db(session), PROJECT, uuid.uuid4(), {8, 3}) is None
    _anti_joined(session)

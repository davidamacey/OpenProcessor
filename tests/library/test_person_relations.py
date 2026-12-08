"""What the graph says of a person on the person's page: who they are often with and the groups they are in
(``knowledge_graph_plan.md`` sections 11 and 12). The reads are replaced; the statements are
``tests/db/test_graph_fact_plans.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any, cast

import pytest

from src.db.repos import graph_fact_reads as reads
from src.db.repos.library_people_reads import PersonRow
from src.services.library.people import listing, relations


PROJECT = uuid.UUID(int=7)
ANA, BEA, CY = (uuid.UUID(int=n) for n in (11, 12, 13))
GROUP = uuid.UUID(int=21)


class Calls:
    def __init__(self) -> None:
        self.excluded: list[Any] = []


@pytest.fixture
def graph(monkeypatch: pytest.MonkeyPatch) -> Calls:
    calls = Calls()

    async def excluded(*_a: Any) -> frozenset[int]:
        return frozenset({99})

    async def often(_s: Any, _p: Any, person: int, excl: Any, limit: int) -> list[reads.OftenWith]:
        calls.excluded.append((person, set(excl), limit))
        return [
            reads.OftenWith(BEA, 'Bea', 41, dt.datetime.fromisoformat('2026-08-14T21:05:00')),
            reads.OftenWith(CY, None, 3, None),
        ]

    async def groups(
        _s: Any, _p: Any, person: int, excl: Any, limit: int
    ) -> list[reads.PersonGroup]:
        calls.excluded.append((person, set(excl), limit))
        return [reads.PersonGroup(5, GROUP, 17), reads.PersonGroup(6, uuid.UUID(int=22), 9)]

    async def members(_s: Any, _p: Any, keys: Any) -> list[reads.GroupMember]:
        assert sorted(keys) == [5, 6]
        return [
            reads.GroupMember(5, ANA, 'Ana'),
            reads.GroupMember(5, BEA, 'Bea'),
            reads.GroupMember(6, ANA, 'Ana'),  # only one live member left: not a group
        ]

    monkeypatch.setattr(relations, 'excluded_persons_in', excluded)
    monkeypatch.setattr(relations.reads, 'often_with', often)
    monkeypatch.setattr(relations.reads, 'groups_of_person', groups)
    monkeypatch.setattr(relations.reads, 'group_members', members)
    return calls


def test_the_facts_carry_wire_ids_names_and_days(graph: Calls) -> None:
    often, groups = asyncio.run(relations.relations_of(cast('Any', None), PROJECT, 1))
    assert [(o.person_id, o.name, o.n_days, o.last_date) for o in often] == [
        (str(BEA), 'Bea', 41, dt.date(2026, 8, 14)),
        (str(CY), None, 3, None),
    ]
    assert [(g.group_id, g.n_days, [(m.person_id, m.name) for m in g.members]) for g in groups] == [
        (str(GROUP), 17, [(str(ANA), 'Ana'), (str(BEA), 'Bea')])
    ]


def test_the_persons_a_rule_keeps_out_are_given_to_both_reads_and_the_lists_are_bounded(
    graph: Calls,
) -> None:
    asyncio.run(relations.relations_of(cast('Any', None), PROJECT, 1))
    assert graph.excluded == [(1, {99}, 6), (1, {99}, 10)]


def test_a_person_with_no_graph_has_empty_lists(
    graph: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(*_a: Any) -> list[Any]:
        return []

    monkeypatch.setattr(relations.reads, 'often_with', none)
    monkeypatch.setattr(relations.reads, 'groups_of_person', none)
    monkeypatch.setattr(relations.reads, 'group_members', none)
    assert asyncio.run(relations.relations_of(cast('Any', None), PROJECT, 1)) == ([], [])


def test_the_page_of_a_person_serves_them(monkeypatch: pytest.MonkeyPatch, graph: Calls) -> None:
    async def counts(*_a: Any, **_k: Any) -> dict[str, int]:
        return {}

    async def birth(*_a: Any) -> dict[int, Any]:
        return {}

    async def viewed(_s: Any, _p: Any, _v: Any, rows: Any) -> Any:
        return rows

    async def values(*_a: Any) -> Any:
        from src.services.library import settings

        return settings.LibraryValues()

    monkeypatch.setattr(listing.reads, 'face_counts', counts)
    monkeypatch.setattr(listing, 'read_birth_dates', birth)
    monkeypatch.setattr(listing, 'viewed_rows', viewed)
    monkeypatch.setattr(listing.settings, 'read_values', values)
    row = PersonRow(1, ANA, 'Ana', False, 3, 2, 'named', None, None)
    view: Any = type('View', (), {'where': '', 'params': {}})()
    page = asyncio.run(listing.read_person(cast('Any', None), PROJECT, row, view))
    assert [o.name for o in page.often_with] == ['Bea', None]
    assert [g.group_id for g in page.groups] == [str(GROUP)]

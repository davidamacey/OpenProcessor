"""The set reads of the graph's triggers as SQL with no database (their plans are
``tests/db/test_graph_trigger_plans.py``, pending the wave run)."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, cast

import pytest
from _fakes import FakeResult, FakeSession, Row

from src.db.repos import graph_trigger_reads as reads


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.asyncio

PROJECT = uuid.uuid4()
START = dt.datetime(2026, 5, 1, 10, 0, tzinfo=dt.UTC)


def _db(session: FakeSession) -> AsyncSession:
    return cast('AsyncSession', session)


@pytest.mark.parametrize('call', ['places', 'groups', 'occasions', 'reunions', 'gaps'])
async def test_no_keys_is_no_statement(call: str) -> None:
    session = FakeSession()
    db = _db(session)
    if call == 'places':
        assert await reads.event_places(db, PROJECT, []) == {}
    elif call == 'groups':
        assert await reads.groups_at(db, PROJECT, [], []) == []
    elif call == 'occasions':
        assert await reads.occasions_at(db, PROJECT, [], []) == {}
    elif call == 'reunions':
        assert await reads.reunions(db, PROJECT, 'present_at', [], [], 365) == []
    else:
        assert await reads.gap_medians(db, PROJECT, 'present_at', []) == {}
    assert session.calls == []


async def test_a_set_larger_than_the_bound_is_refused() -> None:
    too_many = list(range(reads.MAX_KEYS + 1))
    with pytest.raises(ValueError, match='at most'):
        await reads.event_places(_db(FakeSession()), PROJECT, too_many)


async def test_a_reunion_is_read_for_a_person_or_a_group_and_nothing_else() -> None:
    with pytest.raises(ValueError, match='not a relation'):
        await reads.reunions(_db(FakeSession()), PROJECT, 'with', [1], [], 365)
    with pytest.raises(ValueError, match='not a relation'):
        await reads.gap_medians(_db(FakeSession()), PROJECT, 'at', [1])


async def test_a_reunion_is_one_statement_with_the_excluded_and_the_gap_bound() -> None:
    session = FakeSession(FakeResult([Row(source_key=5, event_key=9, previous_end=START)]))
    found = await reads.reunions(_db(session), PROJECT, 'gathered_at', [9, 9, 3], [8, 7], 400)
    assert found == [(5, 9, START)]
    assert len(session.calls) == 1
    assert session.calls[0][1] == {
        'p': PROJECT,
        'rel': 'gathered_at',
        'events': [3, 9],
        'excluded': [7, 8],
        'gap': 400,
    }
    assert 'LIMIT 1' in session.sql(0), 'one probe of the previous row per source and event'


async def test_the_places_of_an_event_come_with_the_place_above_and_its_sight() -> None:
    row = Row(
        event_key=1,
        at_key=10,
        depth=2,
        basis='estimated',
        weight=0.5,
        place_entity=12,
        place_kind='country',
        place_key='country:FR',
        name='France',
        first_seen=START.date(),
        centre_lat=None,
        centre_lon=None,
    )
    found = await reads.event_places(_db(FakeSession(FakeResult([row]))), PROJECT, [1])
    (place,) = found[1]
    assert (place.at_key, place.depth, place.weight, place.place_entity) == (10, 2, 0.5, 12)
    assert (place.sight.kind, place.sight.key, place.sight.basis) == (
        'country',
        'country:FR',
        'estimated',
    )
    assert place.sight.centre is None


async def test_the_groups_at_an_event_never_hold_an_excluded_member() -> None:
    session = FakeSession(
        FakeResult(
            [
                Row(
                    event_key=1,
                    group_key=7,
                    weight=0.5,
                    member_count=4,
                    n_days=9,
                    first_at=None,
                    last_at=None,
                )
            ]
        )
    )
    found = await reads.groups_at(_db(session), PROJECT, [1], [3])
    assert found[0].group_key == 7
    assert "m.relation = 'member'" in session.sql(0)
    assert session.calls[0][1]['excluded'] == [3]


async def test_the_occasions_read_only_the_two_occasion_relations() -> None:
    session = FakeSession(FakeResult([Row(event_key=1, relation='celebrates', weight=0.5)]))
    found = await reads.occasions_at(_db(session), PROJECT, [1], [])
    assert found == {1: [('celebrates', 0.5)]}
    assert session.calls[0][1]['relations'] == ['celebrates', 'birthday_of']


async def test_a_gap_median_is_a_float_per_source() -> None:
    session = FakeSession(FakeResult([Row(source_key=5, median_gap=120)]))
    assert await reads.gap_medians(_db(session), PROJECT, 'present_at', [5]) == {5: 120.0}


async def test_the_about_rows_of_a_memory_are_one_statement_by_source_key() -> None:
    session = FakeSession(FakeResult([Row(memory_key=5, subject_key=9, weight=0.5)]))
    found = await reads.about_of_memories(_db(session), PROJECT, [5, 5])
    assert [(a.memory_key, a.subject_key, a.weight) for a in found] == [(5, 9, 0.5)]
    assert session.calls[0][1] == {'p': PROJECT, 'memories': [5]}
    assert await reads.about_of_memories(_db(session), PROJECT, []) == []
    assert len(session.calls) == 1

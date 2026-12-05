"""The one writer of ``entity_relations`` and its set reads, read as SQL with no database.

``write_diff`` is the only way a stage writes the table: the wanted rows go in as set upserts that rewrite a row
only when a value differs, and the stored rows the stage no longer wants go out in set deletes. These tests read
the statements it sends and what it reports. What only a server can answer (the plans of the statements as the
application role) is in ``tests/db/test_graph_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest
from _fakes import FakeResult, FakeSession
from sqlalchemy.dialects import postgresql

from src.db.repos import graph_relations
from src.domain.graph_model import Relation, StageResult


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.asyncio


PROJECT = uuid.uuid4()
TODAY = dt.date(2026, 12, 4)
ANALYSER = 9


def _db(session: FakeSession) -> AsyncSession:
    return cast('AsyncSession', session)


def _present(person: int, event: int, **extra: Any) -> Relation:
    return Relation(person, 'present_at', event, 0.5, n_photos=3, support=(event,), **extra)


def _diff(session: FakeSession, wanted: list[Relation], stored: list[tuple[int, int]]) -> Any:
    return graph_relations.write_diff(
        _db(session),
        PROJECT,
        'present_at',
        ANALYSER,
        TODAY,
        wanted,
        stored,
    )


async def test_new_rows_go_in_as_one_upsert_that_rewrites_a_row_only_when_a_value_differs() -> None:
    session = FakeSession(FakeResult(rowcount=2))
    result = await _diff(session, [_present(1, 10), _present(2, 10)], [])
    assert result == StageResult(written=2, deleted=0, unchanged=0)
    assert len(session.calls) == 1, 'no delete statement when nothing is stale'
    sql = session.sql(0)
    assert sql.startswith('INSERT INTO entity_relations')
    assert 'ON CONFLICT (src_key, relation, dst_key) DO UPDATE' in sql
    assert 'IS DISTINCT FROM' in sql


async def test_the_day_the_weight_was_computed_for_does_not_decide_whether_a_row_changed() -> None:
    session = FakeSession(FakeResult(rowcount=0))
    await _diff(session, [_present(1, 10)], [])
    sql = session.sql(0)
    where = sql.split(' WHERE ', 1)[1]
    assert 'built_on' not in where, 'a row would be rewritten every day'
    assert 'analyser_id' in where, 'a new analyzer version rewrites every row'
    assert 'built_on = ' in sql.split(' DO UPDATE SET ', 1)[1].split(' WHERE ', 1)[0]


async def test_the_rows_carry_the_project_the_analyser_and_the_day() -> None:
    session = FakeSession(FakeResult(rowcount=1))
    first = dt.datetime.fromisoformat('2024-05-01T09:30')
    last = dt.datetime.fromisoformat('2024-05-01T17:00')
    wanted = Relation(
        1, 'present_at', 10, 0.75, basis=None, n_events=1, n_days=1, n_photos=4,
        first_at=first, last_at=last, support=(10,),
    )  # fmt: skip
    await _diff(session, [wanted], [])
    compiled = session.calls[0][0].compile(dialect=postgresql.dialect())
    params = compiled.params
    assert PROJECT in params.values()
    assert ANALYSER in params.values()
    assert TODAY in params.values()
    assert [10] in params.values(), 'the supporting events are an array'
    assert first in params.values()
    assert last in params.values()


async def test_a_thousand_rows_are_a_handful_of_statements_never_one_per_row() -> None:
    wanted = [_present(p, 10_000 + p) for p in range(1, 1001)]
    stored = [(p, 20_000 + p) for p in range(1, 1001)]
    session = FakeSession(FakeResult(rowcount=1000), FakeResult(rowcount=1000))
    result = await _diff(session, wanted, stored)
    assert len(session.calls) <= 3
    assert result == StageResult(written=1000, deleted=1000, unchanged=0)


async def test_what_the_upsert_left_alone_is_reported_as_unchanged() -> None:
    session = FakeSession(FakeResult(rowcount=1))
    result = await _diff(session, [_present(1, 10), _present(2, 10), _present(3, 10)], [])
    assert result == StageResult(written=1, deleted=0, unchanged=2)


async def test_a_row_given_twice_is_one_row() -> None:
    session = FakeSession(FakeResult(rowcount=1))
    result = await _diff(session, [_present(1, 10), _present(1, 10)], [])
    assert result == StageResult(written=1, deleted=0, unchanged=0)


async def test_stored_rows_the_stage_no_longer_wants_are_deleted_by_key_in_one_statement() -> None:
    session = FakeSession(FakeResult(rowcount=0), FakeResult(rowcount=2))
    result = await _diff(session, [_present(1, 10)], [(1, 10), (2, 10), (3, 11)])
    assert result == StageResult(written=0, deleted=2, unchanged=1)
    assert len(session.calls) == 2
    statement, params = session.calls[1]
    sql = ' '.join(str(statement).split())
    assert sql.startswith('DELETE FROM entity_relations')
    assert 'unnest(CAST(:src AS bigint[]), CAST(:dst AS bigint[]))' in sql
    assert 'r.project_id = :p AND r.relation = :r AND r.src_key = u.s AND r.dst_key = u.d' in sql
    assert params['r'] == 'present_at'
    assert params['p'] == PROJECT
    assert sorted(zip(params['src'], params['dst'], strict=True)) == [(2, 10), (3, 11)]


async def test_nothing_stale_sends_no_delete() -> None:
    session = FakeSession(FakeResult(rowcount=0))
    await _diff(session, [_present(1, 10)], [(1, 10)])
    assert len(session.calls) == 1


async def test_nothing_wanted_and_nothing_stored_sends_nothing() -> None:
    session = FakeSession()
    assert await _diff(session, [], []) == StageResult(0, 0, 0)
    assert session.calls == []


async def test_a_large_delete_is_chunked_to_bound_the_parameter() -> None:
    n = graph_relations.DELETE_CHUNK * 2 + 5
    stored = [(i, i + 1_000_000) for i in range(1, n + 1)]
    session = FakeSession(
        FakeResult(rowcount=graph_relations.DELETE_CHUNK),
        FakeResult(rowcount=graph_relations.DELETE_CHUNK),
        FakeResult(rowcount=5),
    )
    result = await _diff(session, [], stored)
    assert len(session.calls) == 3
    assert result.deleted == n
    assert all(len(call[1]['src']) <= graph_relations.DELETE_CHUNK for call in session.calls)


async def test_a_row_of_another_relation_is_refused_before_any_statement() -> None:
    session = FakeSession()
    stray = Relation(1, 'at', 10, 1.0)
    with pytest.raises(ValueError, match='present_at'):
        await _diff(session, [_present(1, 10), stray], [])
    assert session.calls == []


async def test_a_relation_the_graph_does_not_know_is_refused() -> None:
    session = FakeSession()
    with pytest.raises(ValueError, match='friend_of'):
        await graph_relations.write_diff(
            _db(session),
            PROJECT,
            'friend_of',
            ANALYSER,
            TODAY,
            [],
            [],
        )


async def test_a_symmetric_relation_is_written_in_both_directions_or_refused() -> None:
    session = FakeSession(FakeResult(rowcount=2))
    pair = [Relation(1, 'with', 2, 1.0), Relation(2, 'with', 1, 1.0)]
    result = await graph_relations.write_diff(
        _db(session),
        PROJECT,
        'with',
        ANALYSER,
        TODAY,
        pair,
        [],
    )
    assert result.written == 2
    half = FakeSession()
    with pytest.raises(ValueError, match='both directions'):
        await graph_relations.write_diff(
            _db(half),
            PROJECT,
            'with',
            ANALYSER,
            TODAY,
            [Relation(1, 'with', 2, 1.0)],
            [],
        )
    assert half.calls == []


async def test_a_page_of_stored_keys_is_whole_sources_after_the_last_one_read() -> None:
    session = FakeSession(FakeResult(rows=[(1, 10), (1, 11), (2, 10)]))
    page = await graph_relations.stored_chunk(
        _db(session),
        PROJECT,
        'present_at',
        0,
        500,
    )
    assert page == [(1, 10), (1, 11), (2, 10)]
    statement, params = session.calls[0]
    sql = ' '.join(str(statement).split())
    assert 'SELECT DISTINCT src_key FROM entity_relations' in sql
    assert 'src_key > :after ORDER BY src_key LIMIT :n' in sql
    assert 'ORDER BY r.src_key, r.dst_key' in sql
    assert 'OFFSET' not in sql
    assert params == {'p': PROJECT, 'r': 'present_at', 'after': 0, 'n': 500}


@pytest.mark.parametrize('limit', [0, -1, graph_relations.MAX_KEYS + 1])
async def test_a_page_outside_the_bound_is_refused(limit: int) -> None:
    with pytest.raises(ValueError, match='limit'):
        await graph_relations.stored_chunk(
            _db(FakeSession()),
            PROJECT,
            'present_at',
            0,
            limit,
        )


async def test_the_relations_a_set_of_events_supported_are_read_through_the_definer_function() -> (
    None
):
    session = FakeSession(FakeResult(rows=[(1, 10), (2, 10)]))
    rows = await graph_relations.touched_by_events(
        _db(session),
        'present_at',
        [10, 11],
    )
    assert rows == [(1, 10), (2, 10)]
    statement, params = session.calls[0]
    assert 'public.op_relations_touching(:relation, :events)' in ' '.join(str(statement).split())
    assert params == {'relation': 'present_at', 'events': [10, 11]}


async def test_no_events_is_no_statement() -> None:
    session = FakeSession()
    assert (
        await graph_relations.touched_by_events(
            _db(session),
            'present_at',
            [],
        )
        == []
    )
    assert session.calls == []


async def test_more_events_than_the_bound_are_refused() -> None:
    with pytest.raises(ValueError, match='events'):
        await graph_relations.touched_by_events(
            _db(FakeSession()),
            'present_at',
            list(range(graph_relations.MAX_KEYS + 1)),
        )

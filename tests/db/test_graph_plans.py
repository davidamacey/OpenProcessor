"""Plans of the graph relation writer and its set reads (pending the wave run: needs PostgreSQL 18).

Run as the application role under row-level security (``_app_plan``), against two projects of the same shape
(300 persons, 3,000 events, 18,000 ``present_at`` rows each): a plan that reads the neighbour project, or a whole
relation, shows up in the rows it reads. The statements are the ones ``src/db/repos/graph_relations.py`` sends:
G2 (the stored rows of whole sources, keyset), G3 (the upsert and the delete by key) and G4 (the relations an
event set supported, through the definer function because array overlap is not leakproof).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from types import SimpleNamespace
from typing import Any

import _graph_plan as seed
import psycopg
import pytest
from _app_plan import app_explain, app_plan_with_bodies, as_app, rows_read
from sqlalchemy.dialects import postgresql

from src.db.repos import graph_entities, graph_reads, graph_relations
from src.domain.graph_model import Relation


pytestmark = pytest.mark.db

PERSONS, EVENTS, DEGREE = 300, 3_000, 60
PAGE = 100
LIMIT = 500
HOLIDAYS = 40


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        mine = seed.library(conn, 'graph-plan-a', PERSONS, EVENTS, DEGREE)
        theirs = seed.library(conn, 'graph-plan-b', PERSONS, EVENTS, DEGREE)
        seed.event_details(conn, mine)
        seed.event_details(conn, theirs)
        seed.holiday_entities(conn, mine, HOLIDAYS)
        conn.execute('ANALYZE entities')
        conn.execute('ANALYZE entity_relations')
        conn.execute('ANALYZE event_details')
        yield conn, mine, theirs


def _compiled(statement: Any, **params: Any) -> tuple[str, dict[str, Any]]:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    return str(compiled), {**compiled.params, **params}


def _plan(conn: Any, project: Any, sql: str, params: dict[str, Any]) -> dict[str, Any]:
    raw = app_explain(
        conn, 'EXPLAIN (ANALYZE, FORMAT JSON) ' + sql, params, project=project
    ).fetchone()[0]
    plan = raw if isinstance(raw, list) else json.loads(raw)
    return plan[0]['Plan']


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _scans(plan: dict[str, Any], relation: str = 'entity_relations') -> list[dict[str, Any]]:
    """The nodes that read ``relation``; the ``ModifyTable`` of a write names its target but reads nothing."""
    return [
        n
        for n in _nodes(plan)
        if n.get('Relation Name') == relation and n['Node Type'] != 'ModifyTable'
    ]


def test_g2_a_page_of_whole_sources_is_read_by_index_and_bounded_by_the_page(seeded) -> None:
    conn, mine, _theirs = seeded
    sql, params = _compiled(
        graph_relations.STORED_PAGE_SQL, p=mine.project, r='present_at', after=0, n=PAGE
    )
    plan = _plan(conn, mine.project, sql, params)
    scans = _scans(plan)
    assert scans, plan
    for node in scans:
        assert node['Node Type'] != 'Seq Scan', plan
        assert node.get('Index Name') in {'ix_entity_relations_src', 'pk_entity_relations'}, plan
    # the page of 100 sources and the probes of the join: far under the 36,000 rows of both projects
    assert rows_read(plan, 'entity_relations') <= 3 * PAGE * DEGREE, plan
    assert 'Limit' in {n['Node Type'] for n in _nodes(plan)}


def test_g2_a_page_after_a_cursor_starts_at_the_cursor_not_at_the_start(seeded) -> None:
    conn, mine, _theirs = seeded
    sql, params = _compiled(
        graph_relations.STORED_PAGE_SQL,
        p=mine.project,
        r='present_at',
        after=mine.persons[PERSONS - PAGE // 2],
        n=PAGE,
    )
    plan = _plan(conn, mine.project, sql, params)
    assert rows_read(plan, 'entity_relations') <= 3 * PAGE * DEGREE, plan
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan


def test_g3_the_delete_by_key_reads_the_primary_key_of_the_relation_it_names(seeded) -> None:
    conn, mine, _theirs = seeded
    pairs = [(mine.persons[i], mine.events[(i * DEGREE) % (EVENTS - DEGREE)]) for i in range(200)]
    sql, params = _compiled(
        graph_relations.DELETE_PAIRS_SQL,
        p=mine.project,
        r='present_at',
        src=[s for s, _ in pairs],
        dst=[d for _, d in pairs],
    )
    plan = _plan(conn, mine.project, sql, params)
    scans = _scans(plan)
    assert scans, plan
    for node in scans:
        assert node['Node Type'] != 'Seq Scan', plan
        assert node.get('Index Name') == 'pk_entity_relations', plan
    assert rows_read(plan, 'entity_relations') <= 4 * len(pairs), plan


class _Recorder:
    """The statements ``write_diff`` sends, so the plan test explains the real ones."""

    def __init__(self) -> None:
        self.calls: list[Any] = []

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self.calls.append(statement)
        return SimpleNamespace(rowcount=0)


def _upsert_statement(mine: Any, rows: int) -> Any:
    recorder = _Recorder()
    wanted = [
        Relation(
            mine.persons[i % PERSONS],
            'present_at',
            mine.events[(i * 7 + 1) % EVENTS],
            0.5,
            n_events=1,
            n_days=1,
            n_photos=3,
            first_at=dt.datetime.fromisoformat('2024-01-01T00:00'),
            last_at=dt.datetime.fromisoformat('2024-01-01T00:00'),
            support=(mine.events[(i * 7 + 1) % EVENTS],),
        )
        for i in range(rows)
    ]
    asyncio.run(
        graph_relations.write_diff(
            recorder,  # type: ignore[arg-type]  # a recording session
            mine.project,
            'present_at',
            mine.analyser,
            dt.datetime.now(dt.UTC).date(),
            wanted,
            [],
        )
    )
    assert len(recorder.calls) == 1
    return recorder.calls[0]


def test_g3_the_upsert_resolves_by_the_primary_key_and_a_repeat_writes_no_row(seeded) -> None:
    conn, mine, _theirs = seeded
    sql, params = _compiled(_upsert_statement(mine, 500))
    with as_app(conn, mine.project) as app:
        first = app.execute('EXPLAIN (ANALYZE, FORMAT JSON) ' + sql, params).fetchone()[0]
        second = app.execute('EXPLAIN (ANALYZE, FORMAT JSON) ' + sql, params).fetchone()[0]
    for raw in (first, second):
        plan = (raw if isinstance(raw, list) else json.loads(raw))[0]['Plan']
        assert plan['Node Type'] == 'ModifyTable', plan
        assert plan['Conflict Resolution'] == 'UPDATE', plan
        assert plan['Conflict Arbiter Indexes'] == ['pk_entity_relations'], plan
    again = (second if isinstance(second, list) else json.loads(second))[0]['Plan']
    assert again['Rows Removed by Conflict Filter'] >= 1, (
        'a row that holds the same values is filtered, not rewritten'
    )


def test_g4_the_events_a_relation_supported_are_read_from_the_gin_index_not_by_a_scan(
    seeded,
) -> None:
    conn, mine, _theirs = seeded
    events = mine.events[10:20]
    text_plan = app_plan_with_bodies(
        conn,
        'SELECT src_key, dst_key FROM public.op_relations_touching(%(r)s, %(e)s)',
        {'r': 'present_at', 'e': events},
        project=mine.project,
    )
    assert 'ix_entity_relations_support' in text_plan, text_plan
    assert 'Seq Scan on entity_relations' not in text_plan, text_plan
    assert 'Bitmap Index Scan' in text_plan, text_plan


def test_g4_the_plain_overlap_qual_is_why_the_function_exists(seeded) -> None:
    """``&&`` on arrays is not leakproof, so the planner may not use the GIN index for it under the policy."""
    conn, mine, _theirs = seeded
    leakproof = conn.execute(
        "SELECT bool_or(proleakproof) FROM pg_proc WHERE proname IN ('arrayoverlap', 'arraycontains')"
    ).fetchone()[0]
    assert leakproof is False
    plan = _plan(
        conn,
        mine.project,
        "SELECT src_key FROM entity_relations WHERE relation = 'present_at' AND support && %(e)s::bigint[]",
        {'e': mine.events[10:20]},
    )
    assert all(n.get('Index Name') != 'ix_entity_relations_support' for n in _scans(plan)), plan


def test_g4_the_function_answers_nothing_of_the_neighbour_project(seeded) -> None:
    conn, mine, theirs = seeded
    with as_app(conn, mine.project) as app:
        rows = app.execute(
            'SELECT src_key, dst_key FROM public.op_relations_touching(%s, %s)',
            ('present_at', theirs.events[10:20]),
        ).fetchall()
    assert rows == []


def test_holidays_event_spans_are_a_keyset_read_of_the_event_primary_key(seeded) -> None:
    conn, mine, _theirs = seeded
    sql, params = _compiled(graph_reads.EVENT_SPANS_SQL, p=mine.project, after=0, n=LIMIT)
    plan = _plan(conn, mine.project, sql, params)
    details = _scans(plan, 'event_details')
    assert details, plan
    for node in details:
        assert node['Node Type'] != 'Seq Scan', plan
    assert rows_read(plan, 'event_details') <= 2 * LIMIT, plan
    assert 'Limit' in {n['Node Type'] for n in _nodes(plan)}


def test_holidays_present_persons_probe_the_reverse_index_of_the_event(seeded) -> None:
    conn, mine, _theirs = seeded
    events = mine.events[:50]
    sql, params = _compiled(graph_reads.PRESENT_SQL, p=mine.project, events=events)
    plan = _plan(conn, mine.project, sql, params)
    scans = _scans(plan)
    assert scans, plan
    for node in scans:
        assert node['Node Type'] != 'Seq Scan', plan
        assert node.get('Index Name') == 'ix_entity_relations_dst', plan
    # each person is present at DEGREE of the 3,000 events: about PERSONS * DEGREE / EVENTS per event
    expected = PERSONS * DEGREE * len(events) // EVENTS
    assert rows_read(plan, 'entity_relations') <= 3 * expected + len(events), plan


def test_holidays_holiday_entities_are_read_by_the_project_index(seeded) -> None:
    conn, mine, _theirs = seeded
    sql, params = _compiled(graph_entities.HOLIDAY_ENTITIES, p=mine.project)
    plan = _plan(conn, mine.project, sql, params)
    scans = _scans(plan, 'holiday_details')
    assert scans, plan
    for node in scans:
        assert node['Node Type'] != 'Seq Scan', plan
    assert rows_read(plan, 'holiday_details') <= 2 * HOLIDAYS, plan

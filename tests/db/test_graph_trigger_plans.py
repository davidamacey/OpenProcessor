"""Plans of the reads of the graph's triggers (G8 to G12, G15, G23, G25; pending the wave run: needs PostgreSQL 18).

Explained as the application role under row-level security (``_app_plan``), against two projects of the same shape
(300 persons, 3,000 events, 18,000 ``present_at`` rows each, 40 groups of 6 with 30 gatherings, trips with ``at`` rows
to towns inside a region, and ``celebrates`` rows): a plan that reads the neighbour project, or a whole relation,
shows up in the rows it reads. None may carry a JIT section (``app_explain`` refuses one).
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import _graph_plan as seed
import psycopg
import pytest
from _app_plan import app_explain, rows_read
from sqlalchemy.dialects import postgresql

from src.db.repos import graph_trigger_reads as reads


pytestmark = pytest.mark.db

PERSONS, EVENTS, DEGREE = 300, 3_000, 60
GROUPS, SIZE, GATHERINGS = 40, 6, 30
TRIPS, PER_TRIP, PLACES = 20, 20, 12
ASKED = 200
FILLER_PLACES = 3_000
GAP_DAYS = 365


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        mine = seed.library(conn, 'graph-trigger-a', PERSONS, EVENTS, DEGREE)
        theirs = seed.library(conn, 'graph-trigger-b', PERSONS, EVENTS, DEGREE)
        for library in (mine, theirs):
            seed.event_details(conn, library)
            seed.group_entities(conn, library, GROUPS, SIZE, GATHERINGS)
            seed.trip_places(conn, library, TRIPS, PLACES, PER_TRIP)
            seed.filler_places(conn, library, FILLER_PLACES)
            seed.holiday_entities(conn, library, 1)
            conn.execute(
                'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, n_events, n_days, '
                'n_photos, support, analyser_id, built_on) '
                "SELECT %(p)s, e.k, 'celebrates', h.entity_key, 1, 0, 0, 0, '{}', %(a)s, current_date "
                'FROM unnest(%(events)s::bigint[]) AS e(k) '
                'CROSS JOIN (SELECT entity_key FROM holiday_details WHERE project_id = %(p)s LIMIT 1) h '
                'WHERE e.k %% 10 = 0',
                {'p': library.project, 'a': library.analyser, 'events': library.events},
            )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at) '
                "SELECT k, %s, 'person', 'active', 1, now() FROM unnest(%s::bigint[]) AS k",
                (library.project, library.persons),
            )
        conn.execute('ANALYZE entities')
        conn.execute('ANALYZE entity_relations')
        conn.execute('ANALYZE place_details')
        conn.execute('ANALYZE group_details')
        conn.execute('ANALYZE entity_state')
        yield conn, mine, theirs


def _plan(conn: Any, project: Any, statement: Any, **params: Any) -> dict[str, Any]:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    raw = app_explain(
        conn,
        'EXPLAIN (ANALYZE, FORMAT JSON) ' + str(compiled),
        {**compiled.params, **params},
        project=project,
    ).fetchone()[0]
    return (raw if isinstance(raw, list) else json.loads(raw))[0]['Plan']


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _scans(plan: dict[str, Any], relation: str = 'entity_relations') -> list[dict[str, Any]]:
    return [n for n in _nodes(plan) if n.get('Relation Name') == relation]


def test_g8_the_places_of_a_set_of_events_are_read_by_key_and_climb_the_within_rows(seeded) -> None:
    conn, mine, _theirs = seeded
    events = mine.events[: TRIPS * PER_TRIP][:ASKED]
    plan = _plan(conn, mine.project, reads.EVENT_PLACES_SQL, p=mine.project, keys=events)
    assert _scans(plan), plan
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan, 'place_details')), plan
    assert rows_read(plan, 'entity_relations') <= 4 * len(events), plan


def test_g9_a_reunion_probes_the_previous_row_once_per_person_and_event(seeded) -> None:
    conn, mine, _theirs = seeded
    events = mine.events[100 : 100 + ASKED]
    plan = _plan(
        conn,
        mine.project,
        reads.REUNIONS_SQL,
        p=mine.project,
        rel='present_at',
        events=events,
        excluded=[],
        gap=GAP_DAYS,
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= len(events) * 2 * DEGREE, plan


def test_g9_the_gathering_of_a_group_is_read_the_same_way(seeded) -> None:
    conn, mine, _theirs = seeded
    events = mine.events[:ASKED]
    plan = _plan(
        conn,
        mine.project,
        reads.REUNIONS_SQL,
        p=mine.project,
        rel='gathered_at',
        events=events,
        excluded=[mine.persons[250]],
        gap=GAP_DAYS,
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= len(events) * 2 * GATHERINGS, plan


def test_g23_the_gap_medians_read_only_the_given_sources(seeded) -> None:
    conn, mine, _theirs = seeded
    sources = mine.persons[:50]
    plan = _plan(
        conn, mine.project, reads.GAP_MEDIANS_SQL, p=mine.project, rel='present_at', sources=sources
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= len(sources) * 2 * DEGREE, plan


def test_g10_the_groups_at_a_set_of_events_are_read_by_the_target_index(seeded) -> None:
    conn, mine, _theirs = seeded
    events = mine.events[:ASKED]
    plan = _plan(
        conn,
        mine.project,
        reads.GROUPS_AT_SQL,
        p=mine.project,
        events=events,
        excluded=[mine.persons[250]],
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= 4 * len(events) + 4 * GROUPS * SIZE, plan


def test_g11_the_occasions_of_a_set_of_events_are_the_primary_key_prefix(seeded) -> None:
    conn, mine, _theirs = seeded
    events = mine.events[:ASKED]
    plan = _plan(
        conn,
        mine.project,
        reads.OCCASIONS_AT_SQL,
        p=mine.project,
        events=events,
        relations=list(reads.OCCASION_RELATIONS),
        excluded=[],
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= 4 * len(events), plan
    assert 'JIT' not in json.dumps(plan)


def test_g12_the_last_presence_is_one_probe_per_person(seeded) -> None:
    conn, mine, _theirs = seeded
    persons = mine.persons[:50]
    plan = _plan(
        conn,
        mine.project,
        reads.LAST_SEEN_SQL,
        p=mine.project,
        persons=persons,
        excluded=[mine.persons[250]],
        today=dt.datetime.now(dt.UTC).replace(tzinfo=None),
        long_ago=365,
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= len(persons) * 3, plan


def test_g25_the_group_candidates_read_the_days_index_and_the_members_by_key(seeded) -> None:
    conn, mine, _theirs = seeded
    plan = _plan(
        conn,
        mine.project,
        reads.GROUP_CANDIDATES_SQL,
        p=mine.project,
        excluded=[mine.persons[250]],
        min_days=5,
        span=180,
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= 4 * GROUPS * SIZE, plan
    assert 'JIT' not in json.dumps(plan)


def test_g15_the_about_rows_of_a_set_of_memories_are_the_primary_key_prefix(seeded) -> None:
    conn, mine, _theirs = seeded
    memories = mine.events[:ASKED]  # any entity keys: the statement reads by source key
    plan = _plan(conn, mine.project, reads.ABOUT_SQL, p=mine.project, memories=memories)
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= 4 * len(memories), plan

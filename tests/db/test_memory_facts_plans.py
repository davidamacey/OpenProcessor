"""Plans of the four statements behind the facts of a month or a year (pending the wave run: needs PostgreSQL
18 and the seeded library of 200,000 photos, about 28,000 of them in one year, beside a neighbour's rows).

Each statement is captured from the code that runs it, then explained as the owner role with the planner at
its defaults: the range walks ``ix_photo_state_taken`` (the days, people and places) or
``ix_event_details_range`` (the trips), and no large table is read whole. The grouped aggregates read every
eligible photo of the range once, which is what they count; they are bounded by the range, never the library.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _storage_seed import analyser
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.config.project_context import bind_project
from src.db.repos import library_memory_facts as reads
from src.db.session import async_session_factory, project_tx
from src.services.library.memories.eligibility import eligibility
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photos', 'photo_state', 'faces', 'photo_places', 'event_details'}
# face_state is not listed: the seed holds 20,000 of its rows, a table the planner rightly hash-joins whole
# after the range has chosen the photos; the statement reaches it by the faces of those photos
PEOPLE = 60
TRIPS = 60_000
FACE_EVERY = 5


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        gen = analyser(conn, 'memories', 'facts-plan', '1')
        with seed.seed.unchecked_loading(conn):
            for kind, count in (('person', PEOPLE), ('trip', TRIPS)):
                conn.execute(
                    'INSERT INTO entities (project_id, kind, analyser_id) '
                    'SELECT %s, %s, %s FROM generate_series(1, %s)',
                    (project, kind, gen, count),
                )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
                "member_count, revision, updated_at) SELECT e.entity_key, e.project_id, e.kind, 'n' || "
                "e.entity_key, 'n' || e.entity_key, 'active', 300, 1, now() FROM entities e "
                "WHERE e.project_id = %s AND e.kind IN ('person', 'trip')",
                (project,),
            )
            conn.execute(
                'INSERT INTO event_details (entity_key, project_id, start_local, end_local, '
                'photo_count, away_from_home, segmenter_version, analyser_id) SELECT t.entity_key, '
                "t.project_id, TIMESTAMP '2019-01-01' + (t.n / 24) * INTERVAL '1 day', "
                "TIMESTAMP '2019-01-04' + (t.n / 24) * INTERVAL '1 day', 30, true, 'plan', %s "
                'FROM (SELECT e.entity_key, e.project_id, row_number() OVER (ORDER BY e.entity_key) AS n '
                "FROM entities e WHERE e.project_id = %s AND e.kind = 'trip') t",
                (gen, project),
            )
            # a photo no face pass has finished with is not eligible (it counts as unprocessed), so
            # without these rows the seeded year would hold no eligible photo at all
            for kind in ('face_detector', 'face_grouping'):
                conn.execute(
                    'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                    "SELECT photo_key, project_id, %s, %s, 'done' FROM photos WHERE project_id = %s",
                    (kind, analyser(conn, kind, 'facts-plan', '1'), project),
                )
            conn.execute(
                'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
                'det_score, side_px) SELECT project_id, photo_key, gen_random_uuid(), %s, '
                "'{0.1,0.1,0.3,0.3}', array_fill(0.5::real, ARRAY[10]), 0.9, 80 FROM photos "
                'WHERE project_id = %s AND photo_key %% %s = 0',
                (gen, project, FACE_EVERY),
            )
            conn.execute(
                'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
                "SELECT f.face_key, f.project_id, p.entity_key, 'assigned' FROM faces f JOIN "
                '(SELECT entity_key, row_number() OVER (ORDER BY entity_key) - 1 AS n FROM entities '
                "WHERE project_id = %s AND kind = 'person') p ON f.face_key %% %s = p.n "
                'WHERE f.project_id = %s',
                (project, PEOPLE, project),
            )
        seed.seed.vacuum(
            conn,
            'entities',
            'entity_state',
            'event_details',
            'faces',
            'face_state',
            'analysis_ledger',
        )
        yield conn, project


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _check(conn: Any, name: str, index: str, statement: str, params: Any) -> list[str]:
    plan = conn.execute('EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    used = {n.get('Index Name') for n in nodes}
    problems = []
    if not used & set(index.split('|')):
        problems.append(f'{name}: the plan does not use {index} (it used {sorted(map(str, used))})')
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]} (plan rows {n.get("Plan Rows")}, '
        f'filter {n.get("Filter")}); the plan used {sorted(map(str, used))}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


async def test_every_facts_statement_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(_c: Any, _cur: Any, statement: str, parameters: Any, _x: Any, _m: Any) -> None:
        verb = statement.lstrip().upper().split(' ', 1)[0]
        if label['name'] and verb in ('SELECT', 'WITH') and 'set_config' not in statement:
            captured.append((label['name'], statement, parameters))

    expected: dict[str, str] = {}

    async def step(name: str, index: str, call: Any) -> Any:
        label['name'] = name
        expected[name] = index
        try:
            return await call
        finally:
            label['name'] = ''

    ((slug,),) = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchall()
    ((year,),) = conn.execute(
        'SELECT date_part(%s, min(taken_local))::int FROM photo_state WHERE project_id = %s',
        ('year', project),
    ).fetchall()
    lo = dt.datetime.combine(dt.date(year + 1, 1, 1), dt.time.min)
    hi = dt.datetime.combine(dt.date(year + 2, 1, 1), dt.time.min)
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        with bind_project(record_from_row(await get_row(slug))):
            async with async_session_factory()() as session:
                e = await eligibility(session, project)
        async with async_session_factory()() as session, project_tx(session, project):
            args = (session, project, lo, hi, e.where, e.params)
            days = await step('days of range', 'ix_photo_state_taken', reads.days_of_range(*args))
            await step('top people', 'ix_photo_state_taken', reads.top_people(*args))
            await step('top places', 'ix_photo_state_taken', reads.top_places(*args))
            await step(
                'trips in range',
                'ix_event_details_range',
                reads.trips_in_range(session, project, lo, hi),
            )
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    assert days, 'the seeded year holds eligible photos'
    problems = [
        f'{n}: no statement was captured' for n in expected if n not in {c[0] for c in captured}
    ]
    for name, statement, parameters in captured:
        if name in expected:
            problems += _check(conn, name, expected[name], statement, parameters)
    assert not problems, '\n'.join(problems)

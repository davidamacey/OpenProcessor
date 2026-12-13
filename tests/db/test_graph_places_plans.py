"""Plans of the places reads of the graph (G5 to G7; pending the wave run: needs PostgreSQL 18 and the
100,000-photo library of ``_library_seed`` with one photo in a hundred located, beside a larger neighbour).

Explained as the application role under row-level security (``_app_plan``) with the planner at its defaults:
G5 reads the partial index of the located photos, never the whole of ``photo_state``; G6 is two bounded probes of
that index per event; G7 reads ``membership_state`` and ``photo_places`` by key for a chunk of events. None may carry
a JIT section.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any

import _graph_plan as seed
import psycopg
import pytest
from _app_plan import app_explain, rows_read
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.repos import graph_reads
from src.domain.graph_places import NIGHT_FROM_HOUR, NIGHT_TO_HOUR


pytestmark = pytest.mark.db

LOCATED_ONE_IN = 100
PER_EVENT = 10
CHUNK = 200
WINDOW = dt.timedelta(hours=36)


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project, events = seed.places_library(conn, LOCATED_ONE_IN, PER_EVENT)
    row = conn.execute(
        'SELECT count(*) FROM photo_state WHERE project_id = %s AND lat IS NOT NULL', (project,)
    ).fetchone()
    assert row is not None
    return {'project': str(project), 'events': events, 'located': int(row[0])}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def library(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), handle['events'], handle['located']


def _plan(conn: Any, project: Any, statement: Any, **params: Any) -> dict[str, Any]:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    merged = {**compiled.params, **params}
    raw = app_explain(
        conn, 'EXPLAIN (ANALYZE, FORMAT JSON) ' + str(compiled), merged, project=project
    ).fetchone()[0]
    return (raw if isinstance(raw, list) else json.loads(raw))[0]['Plan']


def _scans(plan: dict[str, Any], relation: str) -> list[dict[str, Any]]:
    found = [plan] if plan.get('Relation Name') == relation else []
    for child in plan.get('Plans', []):
        found.extend(_scans(child, relation))
    return found


def test_g5_the_cells_read_the_partial_index_of_located_photos_not_the_table(library) -> None:
    conn, project, _events, located = library
    plan = _plan(
        conn,
        project,
        graph_reads.CELLS_SQL,
        p=project,
        night_from=NIGHT_FROM_HOUR,
        night_to=NIGHT_TO_HOUR,
    )
    scans = _scans(plan, 'photo_state')
    assert scans, plan
    for node in scans:
        assert node['Node Type'] in {'Index Scan', 'Index Only Scan', 'Bitmap Heap Scan'}, plan
    assert 'ix_photo_state_located_taken' in json.dumps(plan), plan
    assert rows_read(plan, 'photo_state') <= 2 * located, plan


def _bare(conn: Any, project: Any, n: int) -> list[tuple[int, dt.datetime, dt.datetime]]:
    """``n`` events of the project holding no located photo, with their span."""
    rows = conn.execute(
        'SELECT d.entity_key, d.start_local, d.end_local FROM event_details d WHERE d.project_id = %s '
        'AND d.centre_lat IS NULL ORDER BY d.entity_key LIMIT %s',
        (project, n),
    ).fetchall()
    assert len(rows) == n
    return [(int(k), s, e) for k, s, e in rows]


def test_g6_the_neighbours_are_two_bounded_probes_of_the_located_index_per_event(library) -> None:
    conn, project, _events, _located = library
    bare = _bare(conn, project, CHUNK)
    plan = _plan(
        conn,
        project,
        graph_reads.NEIGHBOURS_SQL,
        p=project,
        keys=[b[0] for b in bare],
        starts=[b[1] for b in bare],
        ends=[b[2] for b in bare],
        lows=[b[1] - WINDOW for b in bare],
        highs=[b[2] + WINDOW for b in bare],
    )
    scans = _scans(plan, 'photo_state')
    assert len(scans) == 2, plan
    for node in scans:
        assert node['Index Name'] == 'ix_photo_state_located_taken', plan
    # two probes per event; a probe reads the next located entry, a few more where a photo is hidden or trashed
    assert rows_read(plan, 'photo_state') <= 4 * CHUNK, plan


def test_g7_the_event_places_read_membership_and_places_by_key_for_a_chunk(library) -> None:
    conn, project, events, _located = library
    plan = _plan(
        conn, project, graph_reads.EVENT_PLACES_SQL, p=project, after=events[0] - 1, n=CHUNK
    )
    for relation in ('membership_state', 'photo_places', 'photo_state'):
        for node in _scans(plan, relation):
            assert node['Node Type'] != 'Seq Scan', (relation, plan)
    photos = CHUNK * PER_EVENT
    for relation in ('membership_state', 'photo_places', 'photo_state'):
        assert rows_read(plan, relation) <= 20 * photos, (relation, plan)


def test_g7_a_chunk_after_the_last_event_reads_nothing_of_the_photos(library) -> None:
    conn, project, events, _located = library
    plan = _plan(conn, project, graph_reads.EVENT_PLACES_SQL, p=project, after=events[-1], n=CHUNK)
    assert rows_read(plan, 'membership_state') == 0, plan

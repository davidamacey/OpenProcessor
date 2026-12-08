"""The graph's presence read on a library the planner has no statistics for (pending the wave run: needs PostgreSQL 18).

A bulk import adds a library's rows to tables that hold other libraries' rows: a few hundred photos in a table of
tens of thousands is far under autovacuum's ``autovacuum_analyze_threshold + autovacuum_analyze_scale_factor * rows``
(https://www.postgresql.org/docs/18/runtime-config-vacuum.html), so the new ``project_id`` is unknown to the
statistics until a table is analysed for another reason, and every predicate on it is estimated at one row
(https://www.postgresql.org/docs/18/planner-stats.html; ``ANALYZE`` after a bulk load,
https://www.postgresql.org/docs/18/populate.html#POPULATE-ANALYZE). The application role may not ``ANALYZE`` a
table it does not own, so the statement must not depend on it: on a live import (600 photos, 120 events) the
presence read picked a nested loop that scanned the library's photos, faces and memberships by ``project_id`` once
per row of the join, and one statement held the library queue for 15 minutes.

Run as the application role under row-level security (``_app_plan``): the statement is held to the rows of its own
library, with the table never analysed since the library arrived and again after it was.
"""

from __future__ import annotations

import json
from typing import Any

import _graph_plan as seed
import psycopg
import pytest
from _app_plan import app_explain, rows_read
from _library_seed import unchecked_loading, vacuum
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos import graph_reads
from src.db.repos.library_memory_person_reads import OWNING


pytestmark = pytest.mark.db

OLD_PHOTOS, NEW_PHOTOS, PER_EVENT = 60_000, 600, 5
NEW_EVENTS = NEW_PHOTOS // PER_EVENT
NEW_FIRST_KEY = 1_000_001
TABLES = (
    'entities',
    'entity_state',
    'event_details',
    'photo_state',
    'membership_state',
    'faces',
    'face_state',
)
CHUNK = 2_000
FACES_OF_NEW = NEW_PHOTOS + NEW_PHOTOS // 2


@pytest.fixture(scope='module')
def world(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        with unchecked_loading(conn):
            old = make_project(conn, 'graph-stale-old')
            seed.presence_world(
                conn,
                old,
                photos=OLD_PHOTOS,
                per_event=PER_EVENT,
                first_photo_key=1,
                persons=500,
                assigned=True,
            )
        vacuum(conn, *TABLES)
        # the import: the library's rows arrive after the last analyse, and none of its faces is a person's yet
        new = make_project(conn, 'graph-stale-new')
        with unchecked_loading(conn):
            seed.presence_world(
                conn,
                new,
                photos=NEW_PHOTOS,
                per_event=PER_EVENT,
                first_photo_key=NEW_FIRST_KEY,
                persons=40,
                assigned=False,
            )
        yield conn, new


def _plan(conn: Any, project: Any, statement: Any) -> dict[str, Any]:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    params = {**compiled.params, 'p': project, 'after': 0, 'n': CHUNK, 'owning': list(OWNING)}
    raw = app_explain(
        conn, 'EXPLAIN (ANALYZE, FORMAT JSON) ' + str(compiled), params, project=project
    ).fetchone()[0]
    return (raw if isinstance(raw, list) else json.loads(raw))[0]['Plan']


def _reads_only_the_new_library(plan: dict[str, Any]) -> None:
    # the neighbour holds 100 times the rows: a read of any table that comes near them is a scan of the table
    for table, own in (
        ('photo_state', NEW_PHOTOS),
        ('membership_state', NEW_PHOTOS),
        ('faces', FACES_OF_NEW),
        ('face_state', FACES_OF_NEW),
        ('event_details', NEW_EVENTS),
    ):
        assert rows_read(plan, table) <= 3 * own, (table, plan)


def test_the_presence_read_of_a_library_with_no_statistics_reads_only_its_own_rows(world) -> None:
    conn, new = world
    known = conn.execute(
        "SELECT count(*) FROM pg_stats WHERE tablename IN ('faces', 'photo_state') "
        "AND attname = 'project_id' AND most_common_vals::text LIKE %s",
        (f'%{new}%',),
    ).fetchone()[0]
    assert known == 0, 'the fixture must leave the new library unknown to the statistics'
    _reads_only_the_new_library(_plan(conn, new, graph_reads.PRESENCE_SQL))


def test_the_places_read_of_a_library_with_no_statistics_reads_only_its_own_rows(world) -> None:
    conn, new = world
    _reads_only_the_new_library(_plan(conn, new, graph_reads.EVENT_PLACES_SQL))


def test_the_presence_read_after_an_analyse_reads_only_its_own_rows(world) -> None:
    conn, new = world
    for table in TABLES:
        conn.execute(f'ANALYZE {table}')
    _reads_only_the_new_library(_plan(conn, new, graph_reads.PRESENCE_SQL))
    _reads_only_the_new_library(_plan(conn, new, graph_reads.EVENT_PLACES_SQL))

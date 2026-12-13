"""Plans of the statements the database query audit of 2026-12-05 named (pending the wave run: needs PostgreSQL 18).

The world is :mod:`_query_audit_world`: the project under test sits BETWEEN two neighbours of five times its
size, so a walk of a global key that filters by project reads a neighbour's whole range, as it does on a
deployment of many projects (a single-project world hides it). Each plan is read as the application role bound
to the project (``_app_plan.app_explain``), ``EXPLAIN (ANALYZE, FORMAT JSON)``, the planner at its defaults.
Pass rule per statement: it names the index of revision ``0055_query_indexes`` and the rows it reads (kept or
filtered away, ``_app_plan.scanned``) stay a small multiple of the rows it returns, instead of the neighbour's
range. What each test would show on the tree before the revision is in its docstring.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import _query_audit_world as audit
import psycopg
import pytest
from _app_plan import app_explain, app_plan_with_bodies, rows_read, scanned
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.queries.library_filter import facet_sql
from src.db.repos import (
    jobs_reaper,
    library_place_reads,
    library_report,
    library_search_reads,
    person_faces,
    vlm_work,
)
from src.domain.ingest_class_sources import (
    LABEL_IMPORT_CLASS_SOURCE,
    OPEN_VOCAB_TARGET_CLASS_SOURCE,
    PROPAGATED_CLASS_SOURCE,
)
from src.services.periodic import job_stats


pytestmark = pytest.mark.db


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    built = audit.build(conn)
    return {
        'project': str(built.project),
        'before': str(built.before),
        'after': str(built.after),
        'analyser': built.analyser,
    }


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'photo_capture',
        'photo_state',
        'faces',
        'photo_places',
        'jobs',
        'events',
    ),
)


@pytest.fixture(scope='module')
def world(pg) -> Iterator[tuple[psycopg.Connection[Any], audit.AuditWorld]]:
    handle = seed_handle(pg, PG_SEED)
    built = audit.AuditWorld(
        uuid.UUID(handle['project']),
        uuid.UUID(handle['before']),
        uuid.UUID(handle['after']),
        handle['analyser'],
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn, built


def _psycopg(statement: Any) -> str:
    """A statement's ``:name`` binds as the driver's ``%(name)s`` style, its literal ``%`` (a ``LIKE`` pattern,
    a modulo) doubled as the driver's own escape."""
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement).replace('%', '%%'))


def _plan(
    conn: psycopg.Connection[Any],
    statement: str,
    params: dict[str, Any],
    project: uuid.UUID | None,
) -> dict[str, Any]:
    """The root node of ``EXPLAIN (ANALYZE, FORMAT JSON)`` of ``statement`` as the application role."""
    rows = app_explain(
        conn, 'EXPLAIN (ANALYZE, FORMAT JSON) ' + statement, params, project=project
    ).fetchall()
    plan = rows[0][0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    return plan[0]['Plan']


def _nodes(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in node.get('Plans', []):
        yield from _nodes(child)


def _index_names(plan: dict[str, Any]) -> set[str]:
    return {n['Index Name'] for n in _nodes(plan) if 'Index Name' in n}


def _no_seq_scan(plan: dict[str, Any], table: str) -> None:
    found = [
        n for n in _nodes(plan) if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == table
    ]
    assert not found, f'a sequential scan of {table}: {json.dumps(plan)[:600]}'


# --- A1: the VLM worker's next-pending read -------------------------------------------------------

LIMIT = 64


def _pending(after: int, project: uuid.UUID) -> tuple[str, dict[str, Any]]:
    statement = vlm_work._PENDING.format(
        eligible=vlm_work.eligible_sql(), embedded='TRUE', scope='TRUE'
    )
    params = {
        'p': project,
        'after': after,
        'sel_import': LABEL_IMPORT_CLASS_SOURCE,
        'retry_cutoff': datetime.now(UTC) - timedelta(hours=24),
        'open_vocab_target': OPEN_VOCAB_TARGET_CLASS_SOURCE,
        'propagated': PROPAGATED_CLASS_SOURCE,
        'classifier_sources': ['det_model'],
        'skip_conf': 0.8,
        'busy': [],
        'limit': LIMIT,
    }
    return _psycopg(statement), params


def test_the_pending_read_walks_the_projects_own_key_range_not_its_neighbours(world) -> None:
    """Before 0055 the statement walked ``pk_item_state`` from key 0 and threw away the 40,000 rows of
    the neighbour whose keys are lower (``scanned`` over 40,000); with ``ix_item_state_project_key`` it starts at
    the project's first key."""
    conn, w = world
    sql, params = _pending(0, w.project)
    plan = _plan(conn, sql, params, w.project)
    assert 'ix_item_state_project_key' in _index_names(plan), json.dumps(plan)[:600]
    assert scanned(plan) <= LIMIT * 8, scanned(plan)
    assert rows_read(plan, 'item_state') <= LIMIT * 8, rows_read(plan, 'item_state')


def test_a_poll_after_the_cursor_reads_only_the_rows_after_it(world) -> None:
    """The keyset: the next poll starts after the last key the previous one returned, so the work
    already done is not read again (the old poll restarted at the first key every time)."""
    conn, w = world
    first_key = conn.execute(
        'SELECT min(item_key) FROM item_state WHERE project_id = %s', (w.project,)
    ).fetchone()
    assert first_key is not None
    after = first_key[0] + TARGET_HALF
    sql, params = _pending(after, w.project)
    plan = _plan(conn, sql, params, w.project)
    assert 'ix_item_state_project_key' in _index_names(plan), json.dumps(plan)[:600]
    assert scanned(plan) <= LIMIT * 8, scanned(plan)


TARGET_HALF = audit.TARGET_ROWS // 2


# --- B3, B4: a project's newest capture and its unheld faces ----------------------------------------


def test_the_newest_capture_is_one_probe_of_the_project_key(world) -> None:
    """The project's keys are the middle ones: before 0055 the descending walk of ``pk_photo_capture`` threw
    away the 40,000 rows of the neighbour with the higher keys before the first of the project."""
    conn, w = world
    plan = _plan(conn, _psycopg(library_report._NEWEST_CAPTURE), {'p': w.project}, w.project)
    assert 'ix_photo_capture_project_key' in _index_names(plan), json.dumps(plan)[:600]
    assert scanned(plan) <= 5, scanned(plan)


def test_the_unheld_face_count_stays_inside_the_projects_faces(world) -> None:
    """Counted from a mark inside the project's faces, up to a cap above their number: before 0055 the walk of
    ``pk_faces`` ran on through the 40,000 faces of the neighbour with the higher keys."""
    conn, w = world
    mark = conn.execute(
        'SELECT min(face_key) + 100 FROM faces WHERE project_id = %s', (w.project,)
    ).fetchone()
    assert mark is not None
    plan = _plan(
        conn,
        _psycopg(person_faces._UNHELD_SINCE),
        {'p': w.project, 'mark': mark[0], 'states': list(person_faces.OWNING), 'cap': 100_000},
        w.project,
    )
    assert 'ix_faces_project_key' in _index_names(plan), json.dumps(plan)[:600]
    assert rows_read(plan, 'faces') <= audit.TARGET_ROWS + 100, rows_read(plan, 'faces')


# --- B1: place type-ahead ----------------------------------------------------------------------------


def _suggest(statement: str, project: uuid.UUID, pattern: str) -> tuple[str, dict[str, Any]]:
    sql = library_search_reads.kept_sql(statement, library_search_reads.PLACE_IN_VIEW, [])
    return _psycopg(sql), {'project': project, 'pattern': pattern, 'n': 10}


def test_the_place_suggestions_start_from_the_libraries_places_not_the_gazetteer(world) -> None:
    """Before the rewrite the statement scanned the 200,000 gazetteer rows for every keystroke."""
    conn, w = world
    sql, params = _suggest(library_search_reads._PLACES, w.project, 'place-1%')
    plan = _plan(conn, sql, params, w.project)
    _no_seq_scan(plan, 'geo_places')
    assert rows_read(plan, 'geo_places') <= 2_000, rows_read(plan, 'geo_places')
    assert 'pk_geo_places' in _index_names(plan), json.dumps(plan)[:600]


def test_the_region_suggestions_read_one_gazetteer_row_per_region(world) -> None:
    """Before the rewrite the statement scanned the gazetteer for the region name's pattern."""
    conn, w = world
    sql, params = _suggest(library_search_reads._ADMIN1, w.project, 'region 1%')
    plan = _plan(conn, sql, params, w.project)
    _no_seq_scan(plan, 'geo_places')
    assert 'ix_geo_places_admin1' in _index_names(plan), json.dumps(plan)[:600]
    assert rows_read(plan, 'geo_places') <= 200, rows_read(plan, 'geo_places')


def test_the_first_level_names_of_a_page_are_one_index_probe_per_region(world) -> None:
    """Before 0055 the ``DISTINCT ON`` read every place of each named region."""
    conn, w = world
    pairs = [('DE', 'A0'), ('FR', 'A1'), ('IT', 'A2'), ('US', 'A3'), ('JP', 'A4')]
    plan = _plan(
        conn,
        _psycopg(library_place_reads._ADMIN1_NAMES),
        {'countries': [c for c, _ in pairs], 'codes': [a for _, a in pairs]},
        w.project,
    )
    assert 'ix_geo_places_admin1' in _index_names(plan), json.dumps(plan)[:600]
    assert rows_read(plan, 'geo_places') <= 20, rows_read(plan, 'geo_places')


# --- B2: the class facet -----------------------------------------------------------------------------


def test_the_class_facet_reads_the_items_once_not_once_per_photo(world) -> None:
    """Before the rewrite a lateral subquery ran per photo (8,000 loops for this project, 12,000 on the
    audited one); the classes of every photo are one set joined once: ``item_state`` is read by the project's
    class index once per class of the registry, never once per photo or item (through ``items`` it was 40,000
    probes, one per item and class)."""
    conn, w = world
    sql = _psycopg(
        facet_sql(
            'class_name', ['s.project_id = :project', 's.trashed_at IS NULL'], limit_param='lim'
        )
    )
    plan = _plan(conn, sql, {'project': w.project, 'lim': 20}, w.project)
    loops = [
        int(n.get('Actual Loops', 1))
        for n in _nodes(plan)
        if n.get('Relation Name') in ('items', 'item_state')
    ]
    assert loops, json.dumps(plan)[:600]
    assert max(loops) <= audit.CLASSES, loops


# --- C3: the job gauges and sweeps -------------------------------------------------------------------


def test_the_job_gauges_read_the_open_rows_by_index_only(world) -> None:
    """Before 0055 each gauge read all 60,000 rows of ``jobs`` (a sequential scan every tick). The counts read
    ``ix_jobs_open``; the oldest queued job reads ``ix_jobs_queued`` (revision 0001, ``queued_at`` of the
    queued rows only: a third of the open rows ``ix_jobs_open`` holds)."""
    conn, _ = world
    for statement, index in (
        (job_stats._COUNTS, 'ix_jobs_open'),
        (job_stats._OLDEST, 'ix_jobs_queued'),
    ):
        plan = _plan(conn, str(statement), {}, None)
        assert index in _index_names(plan), json.dumps(plan)[:600]
        assert scanned(plan) <= 1_000, scanned(plan)
        _no_seq_scan(plan, 'jobs')


def test_the_failure_gauge_reads_the_last_days_finished_rows(world) -> None:
    conn, _ = world
    plan = _plan(conn, str(job_stats._FAILED), {}, None)
    assert 'ix_jobs_finished_at' in _index_names(plan), json.dumps(plan)[:600]
    _no_seq_scan(plan, 'jobs')


def test_the_sweep_of_a_system_pause_reads_the_paused_rows(world) -> None:
    conn, _ = world
    plan = _plan(
        conn,
        _psycopg(jobs_reaper._SELECT_SYSTEM_PAUSED),
        {'batch': 100},
        None,
    )
    assert 'ix_jobs_paused' in _index_names(plan), json.dumps(plan)[:600]
    _no_seq_scan(plan, 'jobs')


def test_the_retention_delete_takes_the_oldest_finished_rows_by_index(world, pg) -> None:
    """Before 0055 the subquery read every row of ``jobs`` and sorted them by ``finished_at``."""
    from sqlalchemy.orm import Session

    conn, _ = world
    with Session(pg.engine('super')) as session:
        conditions = jobs_reaper._unreferenced_jobs_conditions(session)
    select_ids = jobs_reaper.oldest_terminal_ids(conditions, timedelta(days=1), 500)
    compiled = select_ids.compile(
        dialect=postgresql.dialect(), compile_kwargs={'render_postcompile': True}
    )
    plan = _plan(conn, str(compiled), dict(compiled.params), None)
    assert 'ix_jobs_finished_at' in _index_names(plan), json.dumps(plan)[:600]
    assert scanned(plan) <= 5_000, scanned(plan)
    _no_seq_scan(plan, 'jobs')


# --- A3: a job delete looks its referencing rows up by index -----------------------------------------


def test_deleting_a_job_finds_its_events_by_index(world) -> None:
    """Before 0055 the cascade to ``events`` read the table's 30,000 rows for each deleted job (the audit
    counted 3,665 scans for 3,626 deleted jobs). The statements of the referential triggers are the
    nested plans ``auto_explain`` logs; the test names the one of ``events`` so it cannot pass by not
    finding it."""
    conn, _ = world
    victim = conn.execute(
        'SELECT j.id FROM jobs j WHERE EXISTS (SELECT 1 FROM events e WHERE e.job_id = j.id) '
        "AND j.status = 'completed' LIMIT 1"
    ).fetchone()
    assert victim is not None
    text_plan = app_plan_with_bodies(
        conn, 'DELETE FROM jobs WHERE id = %s', (victim[0],), project=None
    )
    assert 'events' in text_plan, text_plan
    assert 'Seq Scan on events' not in text_plan, text_plan
    assert 'ix_events_job_id' in text_plan, text_plan

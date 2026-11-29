"""Plans of chapter 9's stage-3 library statements (pending the wave run: needs PostgreSQL 18).

The same frames as ``test_library9_plans.py`` (``_library9_frame``): statements that read an index of
revision 0031 use the ``planner`` frame over this module's own ``@seeded`` loaders; statements the library
query builder compiles use ``library_planner``. A stage-3 lane appends its loaders and tests here. Every
plan runs as the application role.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _library9_frame import (
    assert_plan,
    explain,
    explain_sql as _explain,
    library_planner as _library_planner,
    make_planner,
    named as _named,
    psycopg_style as _psycopg,
    seeded_registry,
)
from _plan_seed import analyse

from src.db.queries.library_filter import LibraryScope, filter_conjuncts
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = pytest.mark.db

SEEDED, seeded = seeded_registry()
planner = pytest.fixture(scope='module', name='planner')(make_planner(SEEDED))
library_planner = pytest.fixture(scope='module', name='library_planner')(_library_planner)


IMPORT_ITEMS = 30_000
IMPORT_BATCH = 500
"""Items of one import batch share an operation: the last operation of a batch is a few hundred rows."""


@seeded('library_import_items')
def _import_items(conn: Any, project: uuid.UUID, base: int) -> None:
    """30,000 imported photos in batches of 500, one minute apart (a Takeout of a decade)."""
    conn.execute(
        'INSERT INTO library_import_items (project_id, source_kind, subject_kind, source_ref, photo_key, '
        'fields, op_id, imported_at) '
        "SELECT %(p)s, 'takeout', 'photo', 'Google Photos/IMG_' || g || '.JPG', %(base)s + g, "
        "'{}'::jsonb, md5(%(base)s || '-' || (g / %(batch)s))::uuid, now() - g * interval '1 minute' "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': IMPORT_ITEMS, 'batch': IMPORT_BATCH},
    )


def test_i1_the_items_of_a_batch_are_locked_by_the_primary_key(planner) -> None:
    """The statement is ``library_imports.LOCK_SQL`` with its recordset of keys written out (the planner needs
    the shape, not 500 literals)."""
    from src.db.repos.library_imports import LOCK_SQL

    conn, params = planner
    keys = ', '.join(f"('photo', 'Google Photos/IMG_{g}.JPG')" for g in range(1, 400))
    statement = (
        _named(LOCK_SQL)
        .replace('jsonb_to_recordset(%(rows)s) AS t(s text, r text)', f'(VALUES {keys}) AS t(s, r)')
        .replace('%(source)s', "'takeout'")
        .replace('%(project)s', '%(p)s')
    )
    plan = explain(conn, statement, params, project=params['p'])
    assert 'pk_library_import_items' in plan, plan
    assert 'Seq Scan on library_import_items' not in plan, plan


def test_i1_the_undo_of_a_batch_finds_its_items_by_operation(planner) -> None:
    from src.db.repos.library_imports import FORGET_SQL

    conn, params = planner
    named = {**params, 'project': params['p'], 'op': uuid.uuid4()}
    assert_plan(
        conn, named, _named(FORGET_SQL), 'library_import_items', 'ix_library_import_items_op'
    )


def test_i2_the_first_page_walks_the_recent_index_backward_and_stops_at_the_limit(planner) -> None:
    from src.db.repos.library_imports import PAGE_FIRST_SQL

    conn, params = planner
    named = {**params, 'project': params['p'], 'n': 101}
    plan = explain(conn, _named(PAGE_FIRST_SQL), named, project=params['p'])
    assert 'ix_library_import_items_recent' in plan, plan
    assert 'Seq Scan on library_import_items' not in plan, plan
    assert 'Sort' not in plan, plan


def test_i2_a_later_page_starts_after_the_keyset_in_the_same_index(planner) -> None:
    from src.db.repos.library_imports import PAGE_AFTER_SQL

    conn, params = planner
    named = {
        **params,
        'project': params['p'],
        'at': dt.datetime.now(dt.UTC) - dt.timedelta(minutes=900),
        'source': 'takeout',
        'subject': 'photo',
        'ref': 'Google Photos/IMG_900.JPG',
        'n': 101,
    }
    plan = explain(conn, _named(PAGE_AFTER_SQL), named, project=params['p'])
    assert 'ix_library_import_items_recent' in plan, plan
    assert 'Seq Scan on library_import_items' not in plan, plan


def test_i2_the_capped_count_reads_the_project_through_an_index(planner) -> None:
    from src.db.repos.library_imports import COUNT_SQL

    conn, params = planner
    named = {**params, 'project': params['p'], 'cap': 10_001}
    plan = explain(conn, _named(COUNT_SQL), named, project=params['p'])
    assert 'library_import_items' in plan
    assert 'Seq Scan on library_import_items' not in plan, plan


@seeded('membership_state')
def _album_members(conn: Any, project: uuid.UUID, base: int) -> None:
    """20,000 album members over 100 albums (entities need no row: the foreign keys are off)."""
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT %(base)s + 1 + mod(g, 100), %(p)s, 'photo', %(base)s + g, 'human' "
        'FROM generate_series(1, 20000) g',
        {'p': project, 'base': base},
    )


def test_i1_the_albums_of_a_batch_are_probed_by_the_membership_primary_key(planner) -> None:
    from src.db.repos.library_imports import MEMBERS_SQL

    conn, params = planner
    named = {**params, 'albums': list(range(1, 40)), 'photos': list(range(1, 400))}
    plan = explain(conn, _named(MEMBERS_SQL), named, project=params['p'])
    assert 'Seq Scan on membership_state' not in plan, plan


def test_i1_what_the_library_serves_is_read_by_the_photo_state_primary_key(planner) -> None:
    from src.db.repos.library_imports import SERVED_SQL

    conn, params = planner
    named = {**params, 'keys': list(range(1, 400))}
    assert_plan(conn, named, _named(SERVED_SQL), 'photo_state', 'pk_photo_state')


# --- lane L-RU: rules with actions (statements A1, A2, A3 and the runs list) --------------------

AUTOMATION_RULE = uuid.UUID('3d5f7a91-4b6c-4e80-9a2e-6c8d0f1b3a45')
AUTOMATION_ROWS = 100_000


@seeded('automation_runs')
def _automation_runs(conn: Any, project: uuid.UUID, base: int) -> None:
    """Half the photos acted on by one action of one rule (the "acted once" rows of a busy rule)."""
    conn.execute(
        'INSERT INTO automation_runs (project_id, rule_id, action_id, action, photo_key, op_id) '
        "SELECT %(p)s, %(rule)s, 'act-1', 'set_favourite', %(base)s + g, gen_random_uuid() "
        'FROM generate_series(2, %(n)s, 2) g',
        {'p': project, 'rule': AUTOMATION_RULE, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('automation_cursors')
def _automation_cursors(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO automation_cursors (rule_id, project_id, rule_revision, after_key) '
        'VALUES (%(rule)s, %(p)s, 1, %(after)s)',
        {'rule': uuid.uuid4() if base else AUTOMATION_RULE, 'p': project, 'after': base + 50_000},
    )


@seeded('analysis_ledger')
def _text_ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """The text reader has settled every photo but one in ten."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT %(base)s + g, %(p)s, 'text_reader', 1, CASE WHEN g %% 10 = 0 THEN 'pending' ELSE 'done' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('claims')
def _confirmed_faces(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_face_id, subject_entity_key) SELECT %(p)s, 'human', 'human', 'face_confirmed', 'face', "
        '%(base)s + g, gen_random_uuid(), %(base)s + 1 FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('label_operations')
def _automation_operations(conn: Any, project: uuid.UUID, base: int) -> None:
    """The library keeps at most 6,000 operations; a rule's runs are a few of them."""
    conn.execute(
        'INSERT INTO label_operations (project_id, kind, status, params, created_by, created_at) '
        "SELECT %(p)s, CASE WHEN g %% 6 = 0 THEN 'automation_run' ELSE 'annotate' END, 'written', "
        "jsonb_build_object('rule_id', %(rule)s::text, 'action', 'archive'), 'human:library', "
        "now() - g * interval '1 minute' FROM generate_series(1, 6000) g",
        {'p': project, 'rule': str(AUTOMATION_RULE)},
    )


def _automation_params(conn: Any, project: uuid.UUID, keys: list[int]) -> dict[str, Any]:
    return {
        'project': project,
        'keys': keys,
        'lim': 1000,
        'rule': str(AUTOMATION_RULE),
        'action_id': 'act-1',
        'after': 50_000,
        'last': 60_000,
        'kind': 'text_reader',
        'n': 10_000,
    }


def _automation_plan(planner: Any, sql: Any, keys: list[int] | None = None) -> str:
    conn, params = planner
    project = params['p']
    found = app_explain(
        conn,
        'EXPLAIN ' + _psycopg(sql),
        _automation_params(conn, project, keys or list(range(50_001, 51_001))),
        project=project,
    )
    return '\n'.join(r[0] for r in found.fetchall())


def test_a1_the_candidates_probe_the_acted_rows_by_the_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    sql = repo.candidate_statement(
        ('s.project_id = :project',), trigger='text_read', action='set_favourite', entity_param=None
    )
    plan = _automation_plan(planner, sql)
    assert 'pk_automation_runs' in plan, plan
    for table in ('automation_runs', 'photo_state', 'analysis_ledger'):
        assert f'Seq Scan on {table}' not in plan, plan


def test_a2_the_cursor_is_read_by_its_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.READ_CURSOR_SQL.text)
    assert 'pk_automation_cursors' in plan, plan


def test_a3_the_window_reads_the_added_index_and_stops_at_its_limit(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.KEYS_AFTER_SQL.text)
    assert 'ix_photo_state_added' in plan, plan
    assert 'Limit' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan


def test_a3_the_first_open_ledger_row_uses_the_open_index(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.FIRST_OPEN_SQL.text)
    assert 'ix_analysis_ledger_open' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan


def test_a3_the_confirmed_faces_walk_their_partial_index_in_order(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.CONFIRMED_AFTER_SQL.text)
    assert 'ix_claims_face_confirmed' in plan, plan
    assert 'Limit' in plan, plan
    assert 'Seq Scan on claims' not in plan, plan


def test_ru_the_runs_of_a_rule_walk_the_recent_operations_index(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.RUNS_SQL.text)
    assert 'ix_label_operations_recent' in plan or 'ix_label_operations_project_kind' in plan, plan
    assert 'Seq Scan on label_operations' not in plan, plan


POINTS = 4_417_512
"""The landmark rows of Overture release 2026-11-18.0 (note RN9a): the planned scale of ``geo_points``."""


@pytest.fixture(scope='module')
def points_planner(pg):
    """``geo_points`` filled to the planned scale with positions spread over the globe, analysed. The table is
    shared reference data, so the rows go away when the module ends."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.execute('DELETE FROM geo_points')
        conn.execute(
            'INSERT INTO geo_points (point_id, gers_id, name, kind, lat, lon, dataset_version) '
            "SELECT g, md5(g::text)::uuid, 'place ' || g, 'park', -60 + ((g * 7919) %% 14000) / 100.0, "
            "-180 + ((g * 104729) %% 36000) / 100.0, 'overture-2026-11-18.0' "
            'FROM generate_series(1, %(n)s) g',
            {'n': POINTS},
        )
        analyse(conn, 'geo_points')
        yield conn
        conn.execute('DELETE FROM geo_points')


def test_pl1_the_nearest_landmark_walks_the_gist_index_per_position(points_planner) -> None:
    """Statement PL1 (lane L-PL): 1,000 positions, one statement, an index scan per position ordered by
    ``<->`` on ``ix_geo_points_point``, no scan of the table."""
    from src.db.repos import library_places

    n = 1_000
    params = {
        'keys': list(range(1, n + 1)),
        'lats': [-55.0 + 0.1 * i for i in range(n)],
        'lons': [-170.0 + 0.3 * i for i in range(n)],
        'max_m': 100.0,
    }
    plan = _explain(points_planner, str(library_places.NEAREST_POINT), params)
    assert 'Index Scan using ix_geo_points_point' in plan, plan
    assert 'Order By: (point(' in plan, plan
    assert 'Seq Scan on geo_points' not in plan, plan


def test_pl2_the_landmark_names_of_a_page_are_read_by_primary_key(points_planner) -> None:
    """Statement PL2 (lane L-PL): the names of the landmarks of one places-list page, by the unique stable id."""
    from src.db.repos import library_place_reads

    rows = points_planner.execute('SELECT md5(g::text)::uuid FROM generate_series(1, 200) g')
    ids = [r[0] for r in rows.fetchall()]
    plan = _explain(points_planner, str(library_place_reads._POINT_NAMES), {'ids': ids})
    assert 'uq_geo_points_gers_id' in plan, plan
    assert 'Seq Scan on geo_points' not in plan, plan


def test_pl3_the_photo_place_line_reads_the_landmark_by_primary_key(points_planner) -> None:
    """Statement PL3 (lane L-PL): the photo's place with its town and its landmark: the ``photo_places`` and
    ``geo_places`` primary keys and the landmark's unique stable id."""
    from src.db.repos import library_photo_reads

    plan = _explain(points_planner, str(library_photo_reads.PLACE_SQL), {'key': 1})
    assert 'uq_geo_points_gers_id' in plan, plan
    assert 'Seq Scan on geo_points' not in plan, plan


def test_pl4_the_landmark_list_of_a_selective_filter_probes_photo_places_by_key(
    library_planner,
) -> None:
    """Statement PL4 (lane L-PL): the places list at level ``point``, under a filter that keeps few photos
    (the favourites): it walks the photos' index and probes ``photo_places`` by primary key."""
    from src.db.repos import library_place_reads

    conn, project = library_planner
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(favourite=True)))
    sql = library_place_reads.places_sql('point', built.where, parent=None, after=False)
    plan = _explain(conn, sql, {**built.params, 'place_limit': 201})
    assert 'ix_photo_state_favourite' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on photo_places' not in plan, plan


@pytest.fixture
def landmark_photos(library_planner):
    """Every thousandth located photo of the library names one of 200 landmarks, as the place job leaves
    it; the column is cleared again when the test ends, the library is shared by the module."""
    conn, project = library_planner
    conn.execute(
        'UPDATE photo_places SET point_gers_id = md5((photo_key %% 200 + 1)::text)::uuid '
        'WHERE project_id = %(p)s AND photo_key %% 1000 = 0',
        {'p': project},
    )
    analyse(conn, 'photo_places')
    try:
        yield conn, project
    finally:
        conn.execute(
            'UPDATE photo_places SET point_gers_id = NULL WHERE project_id = %(p)s', {'p': project}
        )
        analyse(conn, 'photo_places')


def test_pl5_the_point_filter_and_the_point_list_read_photo_places_by_landmark(
    landmark_photos,
) -> None:
    """Statement PL5 (lane L-PL), as the application role: the ``point`` place filter walks
    ``ix_photo_places_point`` and so does the landmark list; neither scans ``photo_places``."""
    from src.db.queries.item_filter.scope import Binder
    from src.db.repos import library_place_reads

    conn, project = landmark_photos
    gers = conn.execute('SELECT md5(42::text)::uuid').fetchone()[0]
    scope = LibraryScope(
        project_id=project, location_policy='store', loaded_points={str(gers): True}
    )
    binder = Binder()
    where = filter_conjuncts(LibraryFilterSpec(place=(f'point:{gers}',)), scope, binder)
    plan = _explain(
        conn, 'SELECT s.photo_key FROM photo_state s WHERE ' + ' AND '.join(where), binder.params
    )
    assert 'ix_photo_places_point' in plan, plan
    assert 'Seq Scan on photo_places' not in plan, plan

    built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
    sql = library_place_reads.places_sql('point', built.where, parent=None, after=False)
    plan = _explain(conn, sql, {**built.params, 'place_limit': 201})
    assert 'ix_photo_places_point' in plan, plan
    assert 'Seq Scan on photo_places' not in plan, plan


# --- stage-3 audit fixes (lane c9-fx5b) -------------------------------------------------------------------

INSTALL_JOBS = 12
OTHER_JOBS = 20_000


@seeded('jobs')
def _install_jobs(conn: Any, project: uuid.UUID, base: int) -> None:
    """The jobs of a deployment: a dozen installs of the points data set (no project, one a month), and per
    project 20,000 jobs of another kind, so the install read must find its newest among a busy table."""
    if base == 0:
        conn.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, finished_at, '
            'created_at) '
            "SELECT NULL, 'library_points', 'library', 'completed', interval '1 hour', 'api', "
            "now() - g * interval '30 days', now() - g * interval '30 days' "
            'FROM generate_series(1, %(n)s) g',
            {'n': INSTALL_JOBS},
        )
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, finished_at, '
        'created_at) '
        "SELECT %(p)s, 'library_places', 'library', 'completed', interval '1 hour', 'system', "
        "now() - g * interval '1 minute', now() - g * interval '1 minute' "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'n': OTHER_JOBS},
    )


def test_pl6_the_last_install_reads_the_newest_job_of_its_kind_by_index(planner) -> None:
    """Statement PL6 (lane L-PL), as the application role: the newest ``library_points`` job of the
    deployment (no project) walks ``ix_jobs_project_recent`` and holds no scan of ``jobs``."""
    from src.db.repos import library_points

    conn, _params = planner
    plan = _explain(conn, str(library_points.LAST_INSTALL), {})
    assert 'ix_jobs_project_recent' in plan, plan
    assert 'Seq Scan on jobs' not in plan, plan


def test_pl7_the_loaded_version_is_read_by_the_primary_key_not_by_a_heap_walk(
    points_planner,
) -> None:
    """Statement PL7 (lane L-PL): the version read of every status call, job start and seed. ``LIMIT 1`` over
    the heap walks the dead tuples a reinstall leaves (about 350 MB until autovacuum); the primary key does not."""
    from src.db.repos import library_points

    plan = _explain(points_planner, str(library_points._VERSION), {})
    assert 'geo_points_pkey' in plan, plan
    assert 'Seq Scan on geo_points' not in plan, plan


def test_mp1_the_motion_photo_work_list_pages_photos_by_the_project_key_index(
    library_planner,
) -> None:
    """Statement MP1 (lane L-MP): the extraction job's page of photos to look at, the work list the capture
    walk shares, here for the ledger kind ``motion_photo`` (100 photos a page)."""
    from src.db.repos import analysers

    conn, project = library_planner
    plan = explain(
        conn,
        _named(analysers._WORK_LIST),
        {'kind': 'motion_photo', 'project': project, 'after': 0, 'analyser': 1, 'n': 100},
        project=project,
    )
    assert 'ix_photos_project_photo' in plan, plan
    for table in ('photos', 'analysis_ledger'):
        assert f'Seq Scan on {table}' not in plan, plan

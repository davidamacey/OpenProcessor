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
from _library9_frame import (
    LIBRARY_TABLES,
    SEED_PROJECT,
    assert_plan,
    explain,
    explain_sql as _explain,
    library_frame,
    named as _named,
    planner_frame,
    planner_tables,
    seed_library,
    seed_planner,
    seeded_registry,
)
from _plan_seed import analyse
from fixtures.seed_cache import Seed

from src.db.queries.library_filter import LibraryScope, filter_conjuncts
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = pytest.mark.db

SEEDED, seeded = seeded_registry()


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


def test_i1_the_saved_hashes_of_a_batch_update_by_the_primary_key(planner) -> None:
    """Audit F6: ``library_imports.SAVE_SQL`` with its recordset written out, as the LOCK test does."""
    from src.db.repos.library_imports import SAVE_SQL

    conn, params = planner
    rows = ', '.join(
        f"('photo', 'Google Photos/IMG_{g}.JPG', '{{}}'::jsonb, NULL::uuid)" for g in range(1, 400)
    )
    statement = (
        _named(SAVE_SQL)
        .replace(
            'jsonb_to_recordset(%(rows)s) AS t(s text, r text, f jsonb, op uuid)',
            f'(VALUES {rows}) AS t(s, r, f, op)',
        )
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


STATE_ROWS = 100_000


@seeded('photo_state')
def _photo_states(conn: Any, project: uuid.UUID, base: int) -> None:
    """The state of 100,000 photos a library holds (the imported ones are the first 30,000), beside a neighbour
    that holds as many: a read of a few hundred keys must find them by the primary key, not by a scan."""
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, time_source, revision, updated_at) '
        "SELECT %(base)s + g, %(p)s, TIMESTAMP '2019-01-01' + g * interval '3 minutes', 'exif', 1, now() "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': STATE_ROWS},
    )


def test_i1_what_the_library_serves_is_read_by_the_photo_state_primary_key(planner) -> None:
    from src.db.repos.library_imports import SERVED_SQL

    conn, params = planner
    named = {**params, 'keys': list(range(1, 400))}
    assert_plan(conn, named, _named(SERVED_SQL), 'photo_state', 'pk_photo_state')


POINTS = 4_417_512
"""The landmark rows of Overture release 2026-11-18.0 (note RN9a): the planned scale of ``geo_points``."""


def _load_points(conn: Any) -> None:
    """``geo_points`` filled to the planned scale with positions spread over the globe, analysed."""
    conn.execute('DELETE FROM geo_points')
    conn.execute(
        'INSERT INTO geo_points (point_id, gers_id, name, kind, lat, lon, dataset_version) '
        "SELECT g, md5(g::text)::uuid, 'place ' || g, 'park', -60 + ((g::bigint * 7919) %% 14000) / 100.0, "
        "-180 + ((g::bigint * 104729) %% 36000) / 100.0, 'overture-2026-11-18.0' "
        'FROM generate_series(1, %(n)s) g',
        {'n': POINTS},
    )
    analyse(conn, 'geo_points')


@pytest.fixture(scope='module')
def points_planner(pg, library_planner):
    """The connection of the library's database, whose ``geo_points`` the library recipe filled. The table is
    shared reference data: a database that is not a cached copy (the gate's own) has the rows removed when
    the module ends, and the gate's own project, which the recipe never ran on, is filled here."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            _load_points(conn)
        yield conn
        if not pg.seed:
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


LOCATED_PHOTOS_PER_LANDMARK = ((4, 'ix_photo_state_favourite'), (500, 'ix_photo_places_point'))
"""How many located photos share one landmark-named photo, and the index the cheaper start reads: a library
shot at parks and sights names one located photo in four (the favourites are the smaller set to walk, then
each is probed in ``photo_places`` by its key), one that names a landmark in 500 starts from the landmark index."""


@pytest.fixture(
    params=LOCATED_PHOTOS_PER_LANDMARK,
    ids=[f'a landmark on one photo in {every}' for every, _ in LOCATED_PHOTOS_PER_LANDMARK],
)
def landmark_share(request, library_planner):
    """``(connection, project, the index the plan starts from)``: one photo in ``every`` is named a landmark,
    the statistics are read again, and the column is cleared when the test ends."""
    every, start_index = request.param
    conn, project = library_planner
    conn.execute(
        'UPDATE photo_places SET point_gers_id = md5((photo_key %% 200 + 1)::text)::uuid '
        'WHERE project_id = %(p)s AND photo_key %% %(every)s = 0',
        {'p': project, 'every': every},
    )
    analyse(conn, 'photo_places')
    try:
        yield conn, project, start_index
    finally:
        conn.execute(
            'UPDATE photo_places SET point_gers_id = NULL WHERE project_id = %(p)s', {'p': project}
        )
        analyse(conn, 'photo_places')


def test_pl4_the_landmark_list_of_a_selective_filter_reads_the_smaller_set_first(
    landmark_share,
) -> None:
    """Statement PL4 (lane L-PL): the places list at level ``point``, under a filter that keeps few photos
    (the favourites). The planner starts from the smaller of the two sets: the favourites when many photos
    name a landmark, the landmark index when few do; neither reads a table in sequence."""
    from src.db.repos import library_place_reads

    conn, project, start_index = landmark_share
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(favourite=True)))
    sql = library_place_reads.places_sql('point', built.where, parent=None, after=False)
    plan = _explain(conn, sql, {**built.params, 'place_limit': 201})
    assert start_index in plan, plan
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
    assert 'pk_geo_points' in plan, plan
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


def _seed_planner(conn: Any) -> dict[str, str]:
    return seed_planner(conn, SEEDED)


def _seed_library(conn: Any) -> dict[str, str]:
    handle = seed_library(conn)
    _load_points(conn)
    return handle


PG_MODULE_OWN_SEED = Seed(_seed_planner, defer_foreign_keys=planner_tables(SEEDED))
"""Keep after the last loader: the tables are those of every loader above."""

PG_SEED = Seed(_seed_library, defer_foreign_keys=(*LIBRARY_TABLES, 'geo_points'))


@pytest.fixture(scope='module')
def planner(pg_module_own: Any) -> Any:
    yield from planner_frame(pg_module_own, PG_MODULE_OWN_SEED)


@pytest.fixture(scope='module')
def library_planner(pg: Any) -> Any:
    yield from library_frame(pg, PG_SEED)

"""Plans of the statements chapter 10 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds. Every plan is explained as the application
role under row-level security (``_app_plan``) and must name its index, hold no JIT section and no
sequential scan of a large table.
"""

from __future__ import annotations

import re

import pytest
from _app_plan import as_app
from _site_plan import assert_plan, explain, plan_of_call
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import jobs_reaper, library_vocabulary_reads as vocabulary
from src.db.repos.library_search_reads import SuggestView


pytestmark = pytest.mark.db

__all__ = ['as_app']


# --- lane B10a: the two indexes of revision 0032 ----------------------------------------------------------

CAPTURE_ROWS = 500_000
JOB_ROWS = 200_000
JOBS_WITH_RESULT = 2_000

PEOPLE = 2_000
FACES_PER_PERSON = 5
ALBUMS = 200
KEYWORDS = 600
TOWNS = 500
GEO_ROWS = 200_000
ALIAS_ROWS = 30_000
GEO_BASE = 80_000_000
CLASSES = 20_000
NO_ADMIN1_FIRST = 1_000
NO_ADMIN1_PHOTOS = 700
NAMES = ['anna', 'person 7', 'summer in rome', 'beach', 'town 12', 'region 3', 'class_9']


def _psycopg(statement: str) -> str:
    """A repository statement (``:name`` binds) in the form the plan connection takes (``%(name)s``)."""
    return re.sub(r'(?<![:\[]):([a-z_]+)\b', r'%(\1)s', statement)


def _seed(conn):
    import uuid

    from _plan_seed import analyse
    from _research_seed import make_project
    from _storage_seed import BOX, analyser

    project = make_project(conn, f'u10-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'u10-{uuid.uuid4().hex[:8]}')
    det = analyser(conn)
    faces_by = analyser(conn, 'face_detector', 'scrfd')
    conn.execute('SET session_replication_role = replica')
    for owner, base in ((project, 0), (other, 10_000_000)):
        conn.execute(
            'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, '
            'camera_make, camera_model) SELECT %(b)s + g, %(p)s, %(a)s, %(s)s, '
            "'MAKE-' || (g %% 12), 'MODEL-' || (g %% 40) FROM generate_series(1, %(n)s) g",
            {'p': owner, 'b': base, 'a': det, 's': 'ok', 'n': CAPTURE_ROWS // 2},
        )
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
            'SELECT %(b)s + g, %(p)s, 1, now() FROM generate_series(1, %(n)s) g',
            {'p': owner, 'b': base, 'n': CAPTURE_ROWS // 2},
        )
        conn.execute(
            'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, '
            'country_code, admin1) SELECT %(b)s + g, %(p)s, %(a)s, %(geo)s + (g %% %(t)s), '
            "CASE WHEN g %% 2 = 0 THEN 'IT' ELSE 'FR' END, 'R' || (g %% 20) "
            'FROM generate_series(1, %(n)s) g',
            {
                'p': owner,
                'b': base,
                'a': det,
                'geo': GEO_BASE,
                't': TOWNS,
                'n': CAPTURE_ROWS // 2,
            },
        )
        conn.execute(  # towns without an admin1: walked apart from the others
            'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, '
            'country_code, admin1) SELECT %(b)s + %(extra)s + g, %(p)s, %(a)s, %(geo)s + %(t)s + (g %% 7), '
            "'IT', NULL FROM generate_series(1, %(n)s) g",
            {
                'p': owner,
                'b': base,
                'a': det,
                'geo': GEO_BASE,
                't': NO_ADMIN1_FIRST,
                'extra': 1_000_000,
                'n': NO_ADMIN1_PHOTOS,
            },
        )
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "SELECT %(p)s, g, 'class_' || g, 'class_' || g FROM generate_series(1, %(n)s) g",
            {'p': owner, 'n': CLASSES},
        )
        for kind, count in (('person', PEOPLE), ('album', ALBUMS), ('keyword', KEYWORDS)):
            conn.execute(
                'WITH e AS (INSERT INTO entities (project_id, kind, analyser_id) '
                'SELECT %(p)s, %(k)s, %(a)s FROM generate_series(1, %(n)s) RETURNING entity_key) '
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, path, '
                'state, member_count, revision, updated_at) SELECT entity_key, %(p)s, %(k)s, '
                "%(k)s || ' ' || entity_key, %(k)s || ' ' || entity_key, "
                "CASE WHEN %(k)s = 'keyword' THEN 'group/' || entity_key END, "
                "'active', 1 + entity_key %% 50, 1, now() FROM e",
                {'p': owner, 'k': kind, 'a': det, 'n': count},
            )
    for owner, base in ((project, 0), (other, 10_000_000)):
        # every person holds faces on photos of the library: a hide rule's probe reads them by person
        conn.execute(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score) '
            "SELECT %(p)s, %(b)s + g, gen_random_uuid(), %(a)s, %(box)s::real[], '{0,0,0,0,0,0,0,0,0,0}', 0.9 "
            'FROM generate_series(1, %(n)s) g',
            {'p': owner, 'b': base, 'a': faces_by, 'box': BOX, 'n': PEOPLE * FACES_PER_PERSON},
        )
        conn.execute(
            'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
            "SELECT f.face_key, f.project_id, e.entity_key, 'assigned' FROM faces f JOIN ("
            'SELECT entity_key, row_number() OVER (ORDER BY entity_key) - 1 AS i FROM entity_state '
            "WHERE project_id = %(p)s AND kind = 'person') e "
            'ON e.i = (f.photo_key - %(b)s - 1) / %(per)s WHERE f.project_id = %(p)s',
            {'p': owner, 'b': base, 'per': FACES_PER_PERSON},
        )
    conn.execute(
        'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, admin1_code, '
        "admin1_name, lat, lon, population, dataset_version) SELECT %(base)s + g, 'Town ' || g, "
        "'Town ' || g, CASE WHEN g %% 2 = 0 THEN 'IT' ELSE 'FR' END, 'R' || (g %% 20), "
        "'Region ' || (g %% 20), 40, 10, g, 'plan-test' FROM generate_series(1, %(n)s) g "
        'ON CONFLICT DO NOTHING',
        {'base': GEO_BASE, 'n': GEO_ROWS},
    )
    conn.execute(  # the region aliases: a table of the size GeoNames gives (about 30,000) and a few known ones
        'INSERT INTO geo_place_aliases (key_name, country_code, admin1_code, name, source) '
        "SELECT 'alias ' || g, CASE WHEN g %% 2 = 0 THEN 'IT' ELSE 'FR' END, 'R' || (g %% 20), "
        "'Alias ' || g, 'geonames' FROM generate_series(1, %(n)s) g",
        {'n': ALIAS_ROWS},
    )
    conn.execute(
        'INSERT INTO geo_place_aliases (key_name, country_code, admin1_code, name, source) VALUES '
        "('sunny three', 'FR', 'R3', 'Sunny Three', 'curated'), "
        "('sunny three', 'FR', 'R5', 'Sunny Three', 'curated'), "
        "('solo alias', 'FR', 'R3', 'Solo Alias', 'curated'), "
        "('unheld alias', 'DE', 'X1', 'Unheld Alias', 'curated')"
    )
    conn.execute(
        'INSERT INTO jobs (kind, queue, status, max_queue_wait, requested_by, finished_at, result) '
        "SELECT 'kind-' || (g %% 8), 'jobs', 'completed', interval '1 hour', 'test', "
        "now() - interval '30 days' + g * interval '1 second', "
        "CASE WHEN g %% %(every)s = 0 THEN '{}'::jsonb END FROM generate_series(1, %(n)s) g",
        {'n': JOB_ROWS, 'every': JOB_ROWS // JOBS_WITH_RESULT},
    )
    conn.execute('RESET session_replication_role')
    conn.execute('VACUUM (ANALYZE) photo_capture')
    conn.execute('VACUUM (ANALYZE) jobs')
    analyse(
        conn, 'photo_capture', 'photo_state', 'photo_places', 'geo_places', 'entities',
        'entity_state', 'project_classes', 'jobs', 'faces', 'face_state', 'geo_place_aliases',
    )  # fmt: skip
    return {'project': str(project)}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def seeded_conn(pg):
    import uuid

    import psycopg

    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project'])


def _no_scan_of(found: str, *tables: str) -> None:
    for table in tables:
        assert f'Seq Scan on {table}' not in found, found


def test_u1_the_named_people_walk_the_people_list_index(seeded_conn) -> None:
    found = explain(
        seeded_conn[0],
        _psycopg(vocabulary.people_sql(())),
        {'project': seeded_conn[1], 'names': NAMES, 'exclude': [], 'n': vocabulary.NAME_LIMIT},
        project=seeded_conn[1],
    )
    assert 'ix_entity_state_list' in found, found
    _no_scan_of(found, 'entity_state')


def test_u1_the_people_under_a_hide_rule_keep_the_index(seeded_conn) -> None:
    found = explain(
        seeded_conn[0],
        _psycopg(vocabulary.people_sql(('s.trashed_at IS NULL',))),
        {
            'project': seeded_conn[1],
            'names': NAMES,
            'exclude': [1],
            'n': 40,
            'owning': ['assigned', 'confirmed'],
        },
        project=seeded_conn[1],
    )
    assert 'ix_entity_state_list' in found, found
    _no_scan_of(found, 'entity_state')


PLACE_BINDS = {
    'names': NAMES,
    'n': vocabulary.NAME_LIMIT,
    'cap': vocabulary.HELD_TOWN_CAP,
    'count_cap': vocabulary.COUNT_CAP,
}
PHOTOS_PER_PROJECT = CAPTURE_ROWS // 2


def _photo_places_rows_read(found: str) -> int:
    """The rows the plan's nodes on ``photo_places`` really returned or threw away, over all loops (a node the
    plan never ran read none)."""
    total, loops = 0, 0
    for line in found.splitlines():
        if '(cost=' in line:
            loops = 0
            if ' on photo_places' in line and '(never executed)' not in line:
                actual = re.search(r'actual[^)]*rows=([\d.]+) loops=(\d+)', line)
                assert actual, line
                loops = int(actual.group(2))
                total += round(float(actual.group(1)) * loops)
        elif loops and (removed := re.search(r'Rows Removed by [A-Za-z ]+: (\d+)', line)):
            total += int(removed.group(1)) * loops
    return total


def test_u2_the_towns_come_from_the_projects_places_to_the_town_table_by_key(seeded_conn) -> None:
    """Audit F4: a group over the photos reads every one of the project's 250,000 entries; the walk reads
    one per held town (500, plus a few countries) and the capped counts of the matched names."""
    found = explain(
        seeded_conn[0],
        _psycopg(vocabulary.places_sql(())),
        {'project': seeded_conn[1], **PLACE_BINDS},
        project=seeded_conn[1],
        analyze=True,
        timing=False,
    )
    assert 'ix_photo_places_filter' in found, found
    assert 'pk_geo_places' in found, found
    _no_scan_of(found, 'photo_places', 'geo_places')
    for aggregate in ('HashAggregate', 'GroupAggregate'):
        assert aggregate not in found, found
    read = _photo_places_rows_read(found)
    assert read < PHOTOS_PER_PROJECT // 20, (read, found)


def test_u2_the_towns_under_a_hide_rule_read_the_photo_state_by_key(seeded_conn) -> None:
    found = explain(
        seeded_conn[0],
        _psycopg(vocabulary.places_sql(('s.trashed_at IS NULL',))),
        {'project': seeded_conn[1], **PLACE_BINDS},
        project=seeded_conn[1],
        analyze=True,
        timing=False,
    )
    assert 'pk_photo_state' in found, found
    _no_scan_of(found, 'photo_places', 'geo_places', 'photo_state')
    read = _photo_places_rows_read(found)
    assert read < PHOTOS_PER_PROJECT // 20, (read, found)


def test_u3_the_regions_come_from_the_projects_places_to_the_town_table_by_key(seeded_conn) -> None:
    """A town with an admin1, a town without one, a region (capped), and nothing for a name unheld."""
    from _app_plan import as_app

    conn, project = seeded_conn
    binds = {
        **PLACE_BINDS,
        'project': project,
        'names': ['town 12', 'town 1003', 'region 3', 'nowhere'],
    }
    with as_app(conn, project) as app:
        rows = app.execute(_psycopg(vocabulary.places_sql(())), binds).fetchall()
    found = {(r[0], r[1] or (r[4], r[5])): r[7] for r in rows}
    assert found == {
        ('town', GEO_BASE + 12): PHOTOS_PER_PROJECT // TOWNS,
        ('town', GEO_BASE + NO_ADMIN1_FIRST + 3): NO_ADMIN1_PHOTOS // 7,
        ('region', ('FR', 'R3')): vocabulary.COUNT_CAP,
    }, rows


def test_u3_a_region_is_found_by_an_alias_through_the_alias_key_and_only_when_held(
    seeded_conn,
) -> None:
    """Two aliases of one region give two rows with their own keys; an alias of two held regions gives a row for
    each; an alias of a region the project holds no photo in gives none."""
    from _app_plan import as_app

    conn, project = seeded_conn
    binds = {
        **PLACE_BINDS,
        'project': project,
        'names': ['sunny three', 'solo alias', 'unheld alias'],
    }
    with as_app(conn, project) as app:
        rows = app.execute(_psycopg(vocabulary.places_sql(())), binds).fetchall()
    assert sorted((r[0], r[4], r[5], r[8]) for r in rows) == [
        ('region', 'FR', 'R3', 'solo alias'),
        ('region', 'FR', 'R3', 'sunny three'),
        ('region', 'FR', 'R5', 'sunny three'),
    ], rows


def test_u3_the_alias_lookup_reads_the_alias_table_by_its_key(seeded_conn) -> None:
    """The names are probed in the table's primary key (it leads with the folded name), never a scan of its
    30,000 rows; the held regions are read once for both the name and the alias match."""
    conn, project = seeded_conn
    binds = {**PLACE_BINDS, 'project': project, 'names': ['sunny three', 'solo alias']}
    found = explain(
        conn,
        _psycopg(vocabulary.places_sql(())),
        binds,
        project=project,
        analyze=True,
        timing=False,
    )
    assert 'pk_geo_place_aliases' in found, found
    _no_scan_of(found, 'geo_place_aliases', 'geo_places', 'photo_places')


def test_u4_the_camera_pairs_are_an_index_only_scan_of_the_camera_index(seeded_conn) -> None:
    found = explain(
        seeded_conn[0],
        _psycopg(vocabulary._CAMERA_PAIRS.text),
        {'project': seeded_conn[1], 'cap': 2_000},
        project=seeded_conn[1],
    )
    assert 'Index Only Scan using ix_photo_capture_camera on photo_capture' in found, found
    _no_scan_of(found, 'photo_capture')


def test_u4b_the_pairs_in_view_probe_the_camera_index_and_the_photo_state_by_key(
    seeded_conn,
) -> None:
    found = explain(
        seeded_conn[0],
        _psycopg(vocabulary.cameras_in_view_sql(())),
        {
            'project': seeded_conn[1],
            'makes': ['MAKE-1', 'MAKE-2'],
            'models': ['MODEL-1', 'MODEL-2'],
            'count_cap': vocabulary.CAMERA_COUNT_CAP,
        },
        project=seeded_conn[1],
    )
    assert 'ix_photo_capture_camera' in found, found
    assert 'pk_photo_state' in found, found
    _no_scan_of(found, 'photo_capture', 'photo_state')


def test_u5_the_albums_and_the_keywords_walk_the_list_index(seeded_conn) -> None:
    for statement in (vocabulary.albums_sql(()), vocabulary.keywords_sql(())):
        found = explain(
            seeded_conn[0],
            _psycopg(statement),
            {'project': seeded_conn[1], 'names': NAMES, 'n': 40},
            project=seeded_conn[1],
        )
        assert 'ix_entity_state_list' in found, found
        _no_scan_of(found, 'entity_state')


def test_u6_the_classes_are_read_by_their_project_key(seeded_conn) -> None:
    found = explain(
        seeded_conn[0],
        _psycopg(vocabulary._CLASSES.text),
        {'project': seeded_conn[1], 'names': NAMES, 'hidden': [], 'n': 40},
        project=seeded_conn[1],
    )
    assert 'pk_project_classes' in found, found
    _no_scan_of(found, 'project_classes')


def test_h1_the_home_latitude_is_read_by_the_towns_key(seeded_conn) -> None:
    conn, project = seeded_conn
    found = explain(
        conn, _psycopg(vocabulary._HOME_LATITUDE.text), {'id': GEO_BASE + 5}, project=project
    )
    assert 'pk_geo_places' in found, found


def test_j2_the_clear_of_short_lived_results_reads_the_result_age_index(seeded_conn) -> None:
    """The statement of ``clear_short_lived_results`` as the reaper runs it (deployment scope, no project)."""
    import datetime as dt

    conn, _ = seeded_conn
    params = {
        'kinds': ['kind-1', 'kind-2'],
        'terminal': ['completed', 'failed'],
        'age': dt.timedelta(hours=1),
        'batch': jobs_reaper.BATCH,
    }
    found = explain(
        conn, _psycopg(jobs_reaper.CLEAR_SHORT_LIVED_RESULTS.text), params, project=None
    )
    assert 'ix_jobs_result_age' in found, found
    assert 'Seq Scan on jobs' not in found, found


def test_u4b_the_function_probes_the_camera_index_and_the_photo_state_by_key(seeded_conn) -> None:
    conn, project = seeded_conn
    plan = plan_of_call(
        conn,
        lambda s: vocabulary.cameras_in_view(
            s, project, [('MAKE-1', 'MODEL-1'), ('', 'MODEL-2')], SuggestView()
        ),
        project=project,
    )
    assert_plan(
        plan,
        ('ix_photo_capture_camera', 'pk_photo_state'),
        never_scanned=('photo_capture', 'photo_state'),
    )

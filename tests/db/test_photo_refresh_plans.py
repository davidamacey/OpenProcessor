"""Plans of the photo-refresh statements committed with their callers (pending the wave run: needs PostgreSQL 18).

Each statement is captured from the code that sends it and explained as the application role under row-level security
(``_app_plan``), on a project of 100,000 photos beside a neighbour project, and must name its index, have no JIT
section and read no table of a library by a sequential scan:

* ``stored_at_keys`` (the member links and the path identity): ``ix_photos_storage_key``;
* ``set_source_versions``, its three forms (the backfill's only-if-unknown write, the plain write, and the touch's
  write guarded by the content hash): the photo's
  primary key, ``pk_photos`` or ``ix_photos_project_photo``, one probe per photo of the batch;
* ``folder_files_page`` (the backfill's page of the ingest queue): ``pk_ingest_source_files`` in key order.

* ``reread_for_refresh`` and ``update_photo_contents`` (the refresh of a group): the photo's primary key;
* ``clear_derived_motion``'s two deletes: ``pk_photo_files`` and ``pk_motion_clips``, one probe per photo;
* each delete of ``clear_refreshed``: ``ix_detections_photo_key``, ``ix_text_lines_photo_key``, ``pk_photo_places``,
  ``pk_meaning_keep_out``, ``ix_exclusion_candidates_photo``, ``ix_entity_edges_subject``, ``pk_analysis_ledger``;
* ``forget_gaps``: ``pk_vector_gaps``; ``forget_box_gaps``: ``uq_region_boxes_item_box`` then ``pk_vector_gaps``;
* ``faces_of_photos``: ``ix_faces_photo_key``; ``delete_faces``: ``pk_faces``, the persons that held them ``pk_face_state``; ``held_item_counts``: ``ix_items_photo``.

* the two conditional health writes (``upsert_findings_if_current``, ``mark_checked_if_current``): the photo's primary
  key, one probe per photo of the batch.

The repair job's statements have their plans in ``tests/db/test_path_repair_plans.py``.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, boxes, detections_and_results, ledger, library, neighbour
from _research_seed import make_model_version, make_project, make_space
from _site_plan import capturing, check_captured, undone_session
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.repos import photo_state, photos
from src.db.repos.library_files import stored_at_keys_statement
from src.db.repos.library_health import H1_MARK_CHECKED_IF_CURRENT_SQL, H3_UPSERT_IF_CURRENT_SQL
from src.db.repos.photo_refresh import (
    CLEAR_CANDIDATES_SQL,
    CLEAR_DETECTIONS_SQL,
    CLEAR_EDGES_SQL,
    CLEAR_FACE_TRAITS_SQL,
    CLEAR_FOCUS_GRIDS_SQL,
    CLEAR_KEEP_OUT_SQL,
    CLEAR_LEDGER_SQL,
    CLEAR_MOTION_CLIPS_SQL,
    CLEAR_MOTION_FILES_SQL,
    CLEAR_PHOTO_TEXT_SQL,
    CLEAR_PLACES_SQL,
    DELETE_FACES_SQL,
    FACES_OF_PHOTOS_SQL,
    FOLDER_FILES_SQL,
    FORGET_BOX_GAPS_SQL,
    FORGET_GAPS_SQL,
    HELD_ITEMS_SQL,
    PERSONS_OF_FACES_SQL,
    UPDATE_CONTENTS_SQL,
    PhotoContent,
    reread_statement,
    update_photo_contents,
)
from src.db.repos.photos import (
    SET_SOURCE_VERSIONS_SQL,
    SET_UNSET_SOURCE_VERSIONS_SQL,
    SET_VERSIONS_OF_CONTENT_SQL,
)


pytestmark = pytest.mark.db

LARGE = (
    'photos',
    'ingest_source_files',
    'detections',
    'text_lines',
    'photo_places',
    'meaning_keep_out',
    'exclusion_candidates',
    'entity_edges',
    'analysis_ledger',
    'vector_gaps',
    'faces',
    'face_state',
    'items',
    'region_boxes',
    'photo_files',
    'motion_clips',
)
"""The tables that hold a row per photo or per queued file."""
FILES = 20_000


def _seed_derived(conn: Any, project: uuid.UUID) -> None:
    """A row in each table ``clear_refreshed`` deletes from, for every photo of the project (the neighbour's
    photos are the many other rows the tables hold)."""
    det = detections_and_results(conn, project)
    ledger(conn, project, det, 'detector')
    conn.execute(
        'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
        "SELECT project_id, photo_key, %s, 0, 'abc', '{0.1,0.1,0.5,0.5}'::real[] FROM photos "
        'WHERE project_id = %s',
        (det, project),
    )
    conn.execute(
        'INSERT INTO photo_places (photo_key, project_id, analyser_id) '
        'SELECT photo_key, project_id, %s FROM photos WHERE project_id = %s',
        (det, project),
    )
    conn.execute(
        "INSERT INTO entities (project_id, kind) SELECT %s, 'meaning' FROM generate_series(1, 5)",
        (project,),
    )
    conn.execute(
        'INSERT INTO meaning_keep_out (photo_key, entity_key, project_id, score) '
        'SELECT p.photo_key, m.entity_key, p.project_id, 0.15 FROM (SELECT entity_key, '
        'row_number() OVER (ORDER BY entity_key) AS i FROM entities WHERE project_id = %s '
        "AND kind = 'meaning') m JOIN photos p ON p.project_id = %s AND (p.photo_key + m.i) %% 40 = 1",
        (project, project),
    )
    conn.execute(
        'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, analyser_id) '
        "SELECT (SELECT min(entity_key) FROM entities WHERE project_id = %s AND kind = 'meaning'), "
        "p.project_id, 'photo', p.photo_key, %s FROM photos p WHERE p.project_id = %s",
        (project, det, project),
    )
    conn.execute(
        'INSERT INTO exclusion_rules (rule_key, project_id, subject_kind, subject, level, revision) '
        "OVERRIDING SYSTEM VALUE VALUES (%s, %s, 'date_range', '{}'::jsonb, 'hide', 1)",
        (RULE_KEY, project),
    )
    conn.execute(
        'INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, evidence, score) '
        "SELECT project_id, %s, photo_key, 'context', 0.5 FROM photos WHERE project_id = %s",
        (RULE_KEY, project),
    )
    version = make_model_version(conn, f'm{project.hex[:10]}')
    space = make_space(conn, project, version, 'pe_core_v1')
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score) '
        "SELECT project_id, photo_key, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', "
        'array_fill(0.5::real, ARRAY[10]), 0.9 FROM photos WHERE project_id = %s',
        (det, project),
    )
    conn.execute(
        "INSERT INTO entities (project_id, kind) SELECT %s, 'person' FROM generate_series(1, 5)",
        (project,),
    )
    conn.execute(
        'INSERT INTO face_state (face_key, project_id, person_state, person_entity_key) '
        "SELECT f.face_key, f.project_id, CASE WHEN f.face_key %% 4 = 0 THEN 'unassigned' ELSE 'assigned' END, "
        'CASE WHEN f.face_key %% 4 <> 0 THEN p.entity_key END FROM faces f '
        'CROSS JOIN LATERAL (SELECT min(entity_key) AS entity_key FROM entities WHERE project_id = %s '
        "AND kind = 'person') p WHERE f.project_id = %s",
        (project, project),
    )
    conn.execute(
        'INSERT INTO vector_gaps (space_id, project_id, subject_key, reason) '
        "SELECT %s, project_id, photo_key, 'failed' FROM photos WHERE project_id = %s",
        (space, project),
    )
    conn.execute(
        'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
        "SELECT photo_key, project_id, 'motion', 'store/clip/' || photo_key || '.mp4', 900 FROM photos "
        'WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO motion_clips (project_id, photo_key, storage_key, tracks_reader, size_bytes) '
        "SELECT project_id, photo_key, 'store/clip/' || photo_key || '.mp4', '3', 900 FROM photos "
        'WHERE project_id = %s',
        (project,),
    )
    boxes(conn, project, det)
    box_space = make_space(conn, project, version, 'pe_box_v1', target='box')
    conn.execute(
        'INSERT INTO vector_gaps (space_id, project_id, subject_key, reason) '
        "SELECT %s, project_id, box_key, 'failed' FROM region_boxes WHERE project_id = %s",
        (box_space, project),
    )


RULE_KEY = 900_000_001
"""A rule key far above any the identity hands out, so the seeded rule never meets another test's."""


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'refresh-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    neighbour(conn, photos=200_000)
    source = conn.execute(
        "INSERT INTO ingest_sources (project_id, name, kind, config, schedule) VALUES (%s, 'lib', "
        "'folder', '{\"path\": \"/lib\"}'::jsonb, '{}'::jsonb) RETURNING id",
        (project,),
    ).fetchone()
    assert source is not None
    conn.execute(
        'INSERT INTO ingest_source_files (source_id, file_key, status, image_id) '
        "SELECT %(source)s, '/lib/' || photo_key || E'.jpg\\x1f1:2', 'done', "
        "encode(uuid_send(image_id), 'hex') FROM photos WHERE project_id = %(project)s "
        'ORDER BY photo_key LIMIT %(n)s',
        {'source': source[0], 'project': project, 'n': FILES},
    )
    _seed_derived(conn, project)
    analyse(conn, 'photos', 'ingest_source_files', 'ingest_sources', *LARGE[2:])
    return {'project': str(project), 'source': str(source[0])}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'ingest_source_files',
        'detections',
        'item_region_results',
        'analysis_ledger',
        'text_lines',
        'photo_places',
        'faces',
        'face_state',
        'region_boxes',
        'box_state',
        'photo_files',
        'motion_clips',
        'entity_edges',
        'vector_gaps',
        'meaning_keep_out',
        'exclusion_candidates',
    ),
)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), uuid.UUID(handle['source'])


def _plan(
    conn: Any, project: uuid.UUID, statement: Any, params: dict[str, Any] | None = None
) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = app_explain(
        conn, 'EXPLAIN ' + str(compiled), {**compiled.params, **(params or {})}, project=project
    )
    return '\n'.join(r[0] for r in plan.fetchall())


def _assert_indexed(plan: str, *indexes: str) -> None:
    assert any(i in plan for i in indexes), plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_photos_of_a_batch_of_storage_keys_are_one_range_read_of_the_storage_key_index(
    planner,
) -> None:
    conn, project, _source = planner
    keys = [f'k/{n}' for n in (5, 500, 50_000)]

    plan = _plan(conn, project, stored_at_keys_statement(project, keys))

    _assert_indexed(plan, 'ix_photos_storage_key')


@pytest.mark.parametrize('statement', [SET_SOURCE_VERSIONS_SQL, SET_UNSET_SOURCE_VERSIONS_SQL])
def test_a_batch_of_versions_is_written_by_the_photo_primary_key(planner, statement) -> None:
    conn, project, _source = planner
    params = {'project': project, 'keys': [5, 500, 50_000], 'versions': ['1:2', '3:4', '5:6']}

    plan = _plan(conn, project, statement, params)

    _assert_indexed(plan, 'pk_photos', 'ix_photos_project_photo')


def test_a_touch_writes_the_version_by_the_primary_key_guarded_by_the_content_hash(planner) -> None:
    conn, project, _source = planner
    params = {
        'project': project,
        'keys': [5, 500, 50_000],
        'versions': ['1:2', '3:4', '5:6'],
        'shas': [b'\x02' * 32] * 3,
    }

    plan = _plan(conn, project, SET_VERSIONS_OF_CONTENT_SQL, params)

    # the guard ``content_sha256 = v.sha`` is the unique ``(project_id, content_sha256)`` index: one row a probe,
    # the same bound as the primary key
    _assert_indexed(plan, 'pk_photos', 'ix_photos_project_photo', 'uq_photos_sha256')


def test_the_folder_files_page_walks_the_queue_by_its_primary_key(planner) -> None:
    conn, project, source = planner
    params = {
        'project': project,
        'after_source': source,
        'after_file': f'/lib/{FILES // 2}.jpg\x1f1:2',
        'n': 500,
    }

    plan = _plan(conn, project, FOLDER_FILES_SQL, params)

    _assert_indexed(plan, 'pk_ingest_source_files')


KEYS = [5, 500, 50_000]


def test_the_group_is_reread_by_the_photo_primary_key(planner) -> None:
    conn, project, _source = planner

    plan = _plan(conn, project, reread_statement(project, KEYS))

    _assert_indexed(plan, 'pk_photos', 'ix_photos_project_photo')


def test_the_contents_of_a_group_are_written_by_the_photo_primary_key(planner) -> None:
    conn, project, _source = planner
    n = len(KEYS)
    params = {
        'project': project,
        'keys': KEYS,
        'imohashes': [b'\x01' * 16] * n,
        'shas': [b'\x02' * 32] * n,
        'sizes': [3] * n,
        'widths': [4] * n,
        'heights': [5] * n,
        'frames': [1] * n,
        'routes': ['gpu'] * n,
        'versions': ['1:2'] * n,
        'tags': [None] * n,
        'jobs': [None] * n,
        'requests': [None] * n,
    }

    plan = _plan(conn, project, UPDATE_CONTENTS_SQL, params)

    _assert_indexed(plan, 'pk_photos', 'ix_photos_project_photo')


@pytest.mark.parametrize(
    ('statement', 'indexes'),
    [
        (CLEAR_DETECTIONS_SQL, ('ix_detections_photo_key',)),
        (CLEAR_PHOTO_TEXT_SQL, ('ix_text_lines_photo_key',)),
        (CLEAR_PLACES_SQL, ('pk_photo_places',)),
        (CLEAR_KEEP_OUT_SQL, ('pk_meaning_keep_out',)),
        (CLEAR_CANDIDATES_SQL, ('ix_exclusion_candidates_photo',)),
        (CLEAR_FACE_TRAITS_SQL, ('pk_photo_face_traits',)),
        (CLEAR_FOCUS_GRIDS_SQL, ('pk_photo_focus_grids',)),
        (CLEAR_LEDGER_SQL, ('pk_analysis_ledger',)),
    ],
    ids=[
        'detections',
        'text_lines',
        'photo_places',
        'meaning_keep_out',
        'candidates',
        'face_traits',
        'focus_grids',
        'ledger',
    ],
)
def test_each_delete_of_a_refresh_reaches_its_rows_through_an_index_on_the_photo(
    planner, statement, indexes
) -> None:
    conn, project, _source = planner

    plan = _plan(conn, project, statement, {'keys': KEYS})

    _assert_indexed(plan, *indexes)


@pytest.mark.parametrize(
    ('statement', 'index'),
    [(CLEAR_MOTION_FILES_SQL, 'pk_photo_files'), (CLEAR_MOTION_CLIPS_SQL, 'pk_motion_clips')],
    ids=['member_files', 'clip_facts'],
)
def test_the_derived_motion_clips_of_a_group_are_deleted_by_their_primary_key(
    planner, statement, index
) -> None:
    conn, project, _source = planner
    clips = [f'store/clip/{k}.mp4' for k in KEYS]

    plan = _plan(conn, project, statement, {'keys': KEYS, 'clips': clips})

    _assert_indexed(plan, index)


def test_the_pixel_edges_of_a_group_are_found_by_the_subject_index(planner) -> None:
    conn, project, _source = planner

    plan = _plan(
        conn, project, CLEAR_EDGES_SQL, {'project': project, 'keys': KEYS, 'kinds': ['meanings']}
    )

    _assert_indexed(plan, 'ix_entity_edges_subject', 'pk_entity_edges')


def test_the_gaps_of_the_boxes_of_held_items_are_forgotten_through_the_item_box_index(
    planner,
) -> None:
    conn, project, _source = planner
    spaces = [
        r[0]
        for r in conn.execute(
            "SELECT id FROM embedding_spaces WHERE project_id = %s AND target = 'box'", (project,)
        )
    ]
    items = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM (SELECT item_key, row_number() OVER (ORDER BY item_key) AS n '
            'FROM region_boxes WHERE project_id = %s) t WHERE n IN (5, 500, 50000)',
            (project,),
        )
    ]
    assert len(spaces) == 1
    assert len(items) == 3

    plan = _plan(conn, project, FORGET_BOX_GAPS_SQL, {'spaces': spaces, 'items': items})

    _assert_indexed(plan, 'uq_region_boxes_item_box')
    _assert_indexed(plan, 'pk_vector_gaps')


def test_the_gaps_of_a_group_are_forgotten_by_the_primary_key(planner) -> None:
    conn, project, _source = planner
    spaces = [uuid.uuid4()]

    plan = _plan(conn, project, FORGET_GAPS_SQL, {'spaces': spaces, 'keys': KEYS})

    _assert_indexed(plan, 'pk_vector_gaps')


def test_the_faces_of_a_group_are_found_by_the_photo_index_and_their_analyser_by_its_key(
    planner,
) -> None:
    conn, project, _source = planner

    plan = _plan(conn, project, FACES_OF_PHOTOS_SQL, {'project': project, 'keys': KEYS})

    _assert_indexed(plan, 'ix_faces_photo_key')


def test_the_old_faces_are_deleted_by_the_face_primary_key(planner) -> None:
    conn, project, _source = planner

    plan = _plan(conn, project, DELETE_FACES_SQL, {'project': project, 'keys': KEYS})

    _assert_indexed(plan, 'pk_faces', 'uq_faces_face_id')


def test_the_items_a_run_did_not_find_are_counted_through_the_photo_index(planner) -> None:
    conn, project, _source = planner

    plan = _plan(conn, project, HELD_ITEMS_SQL, {'keys': KEYS, 'found': [1, 2, 3]})

    _assert_indexed(plan, 'ix_items_photo')


def test_the_persons_that_held_the_faces_are_found_by_the_face_state_primary_key(planner) -> None:
    conn, project, _source = planner

    plan = _plan(conn, project, PERSONS_OF_FACES_SQL, {'keys': KEYS})

    _assert_indexed(plan, 'pk_face_state', 'face_state_pkey')


def test_the_conditional_check_stamp_probes_the_photo_primary_key_once_per_photo(planner) -> None:
    conn, project, _source = planner
    params = {'project': project, 'keys': KEYS, 'hashes': [b'\x01' * 32, None, b'\x03' * 32]}

    plan = _plan(conn, project, H1_MARK_CHECKED_IF_CURRENT_SQL, params)

    _assert_indexed(plan, 'pk_photos', 'ix_photos_project_photo')


def test_the_conditional_finding_write_locks_the_photos_by_primary_key_before_it_inserts(
    planner,
) -> None:
    conn, project, _source = planner
    params = {
        'project': project,
        'job': None,
        'exp_keys': KEYS,
        'exp_hashes': [b'\x01' * 32, None, b'\x03' * 32],
        'kinds': ['checksum_mismatch'] * 3,
        'photo_keys': KEYS,
        'paths': [f'source/lib/{k}.jpg' for k in KEYS],
        'details': ['{}'] * 3,
    }

    plan = _plan(conn, project, H3_UPSERT_IF_CURRENT_SQL, params)

    _assert_indexed(plan, 'pk_photos', 'ix_photos_project_photo')
    assert 'LockRows' in plan, plan


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_functions_of_a_refresh_write_the_photo_and_its_state_by_primary_key(
    planner,
) -> None:
    conn, project, _source = planner
    keys = [r[0] for r in conn.execute(
        'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 3', (project,)
    )]  # fmt: skip

    def content(n: int) -> PhotoContent:
        return PhotoContent(
            imohash=bytes([n]) * 16,
            content_sha256=bytes([n]) * 32,
            size_bytes=3,
            width=4,
            height=5,
            frame=1,
            decode_route='gpu',
            source_version='1:2',
        )

    primary = ('pk_photos', 'ix_photos_project_photo')
    with capturing() as capture:
        async with undone_session(project) as session:
            capture.step('the contents of a group', primary)
            await update_photo_contents(
                session, project, [(k, content(0xA0 + i)) for i, k in enumerate(keys[:2])]
            )
            capture.step('the hash of one photo', primary)
            await photos.set_content_sha256(session, keys[2], b'\xb3' * 32)
            capture.step('is the project a library', ('pk_projects', 'projects_pkey'))
            await photo_state.is_library(session, project)
            capture.step('the states of erased photos', 'pk_photo_state')
            await photo_state.delete_photo_states(session, project, keys)
    check_captured(conn, capture, project=project, large=set(LARGE))

"""Plans of the statements that take plate text out of the stored rows (pending the wave run:
needs PostgreSQL 18 and a library of 100,000 photos, one item and one box each, one whole-photo line
and one reading per photo, a text claim on one photo in a hundred, and a neighbour project beside it).

Every statement is a module constant of ``src/db/repos/plate_text_purge.py`` or
``plate_text_claims.py``, explained as the owner role with the planner at its defaults. The plan must
name the index of the statement and hold no sequential scan of a large table.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, boxes, claims, library, neighbour
from _research_seed import make_project
from _storage_seed import analyser
from fixtures.seed_cache import Seed, seed_handle
from psycopg.types.json import Jsonb
from sqlalchemy import text

from src.db.repos import plate_text_claims as claim_repo, plate_text_purge as repo


pytestmark = pytest.mark.db

BIG = ('photos', 'items', 'region_boxes', 'box_state', 'box_texts', 'text_lines', 'claims')
SAMPLE = 1000
RUNS_OF_OTHERS = 3000


def _seed_text(conn: Any, project: uuid.UUID, reader: int) -> None:
    conn.execute(
        'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
        "SELECT project_id, photo_key, %s, 0, 'LINE' || photo_key, '{0.1,0.1,0.2,0.2}'::real[] "
        'FROM photos WHERE project_id = %s ORDER BY photo_key',
        (reader, project),
    )
    conn.execute(
        'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text, confidence) '
        "SELECT box_key, project_id, 'ocr', %s, 'READ' || box_key, 0.9 FROM region_boxes "
        'WHERE project_id = %s ORDER BY box_key',
        (reader, project),
    )
    for days, version in ((60, '1'), (1, '2')):
        conn.execute(
            'INSERT INTO region_text_runs (project_id, trigger, reader, reader_version, started_at, '
            "finished_at, created_by) VALUES (%s, 'region_pass', 'ocr', %s, "
            "now() - make_interval(days => %s), now() - make_interval(days => %s), 'test')",
            (project, version, days, days),
        )
    conn.execute(
        'UPDATE box_texts SET run_id = (SELECT id FROM region_text_runs WHERE project_id = %s '
        "AND reader_version = CASE box_texts.box_key %% 2 WHEN 0 THEN '1' ELSE '2' END) "
        'WHERE project_id = %s',
        (project, project),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        'subject_crop_id, subject_box_id, subject_bbox, subject_frame, payload) '
        "SELECT project_id, 'human', 'api', 'box_created', 'box', photo_key, crop_id, 'b9', "
        '\'{0.1,0.1,0.5,0.5}\'::real[], 1, \'{"text": "TYPED"}\'::jsonb FROM items '
        'WHERE project_id = %s AND item_key %% 100 = 0 ORDER BY item_key',
        (project,),
    )


CLASSES = ('car', 'truck', 'bus', 'van', 'person', 'bike', 'sign', 'tree')
PROPOSALS = 60
"""Distinct detector proposal names (``car`` and ``truck`` among them): a project's detections span many
names, so one name is a small share of them and a filter on it must not be what bounds the read."""


def _seed_scope(conn: Any, project: uuid.UUID, det: int, *, classed: bool) -> None:
    """A detection per item whose proposal name is one of :data:`PROPOSALS`; with ``classed`` also a
    registry of :data:`CLASSES` and every item's ``class_id`` (a quarter of the items hold ``car`` or
    ``truck``, the marked classes of the plan)."""
    conn.execute(
        'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name, '
        'proposal_name, confidence) '
        "SELECT project_id, photo_key, item_key, %s, '{0,0,1,1}', 'car', "
        "(ARRAY['car', 'truck'] || ARRAY(SELECT 'proposal' || g FROM generate_series(1, %s) g))"
        '[item_key %% %s + 1], 0.9 FROM items WHERE project_id = %s ORDER BY item_key',
        (det, PROPOSALS - 2, PROPOSALS, project),
    )
    if not classed:
        return
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, %s)',
        (project, len(CLASSES)),
    )
    for class_id, name in enumerate(CLASSES):
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            'VALUES (%s, %s, %s, %s)',
            (project, class_id, name, name),
        )
    conn.execute(
        'UPDATE item_state SET class_id = item_key %% %s WHERE project_id = %s',
        (len(CLASSES), project),
    )


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = make_project(conn, f'itpurge-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    det = analyser(conn, 'region_stage', 'region', '1')
    boxes(conn, project, det)
    claims(conn, project)
    _seed_scope(conn, project, det, classed=True)
    reader = analyser(conn, 'text_reader', 'reader', '1')
    _seed_text(conn, project, reader)
    other = neighbour(conn)
    boxes(conn, other, det)
    _seed_scope(conn, other, det, classed=False)
    _seed_text(conn, other, reader)
    # a deployment keeps the finished runs of every project: the neighbour's, so a project's own two are few
    # among many and its index range is what a read of them takes
    conn.execute(
        'INSERT INTO region_text_runs (project_id, trigger, reader, reader_version, started_at, '
        "finished_at, created_by) SELECT %s, 'region_pass', 'ocr', g::text, "
        "now() - make_interval(days => g %% 365), now() - make_interval(days => g %% 365), 'test' "
        'FROM generate_series(3, %s) g',
        (other, RUNS_OF_OTHERS),
    )
    analyse(
        conn,
        'photos',
        'items',
        'item_state',
        'detections',
        'project_classes',
        'region_boxes',
        'box_state',
        'box_texts',
        'region_text_runs',
        'text_lines',
        'claims',
    )
    items = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM items WHERE project_id = %s ORDER BY item_key LIMIT %s',
            (project, SAMPLE),
        )
    ]
    photos = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM items WHERE item_key = ANY(%s) ORDER BY photo_key', (items,)
        )
    ]
    ids = [
        r[0]
        for r in conn.execute(
            'SELECT claim_id FROM claims WHERE project_id = %s ORDER BY claim_id LIMIT %s',
            (project, SAMPLE),
        )
    ]
    return {'project': str(project), 'items': items, 'photos': photos, 'ids': ids}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        *BIG,
        'detections',
        'region_text_runs',
        'item_state',
    ),
)


@pytest.fixture(scope='module')
def world(pg: Any):
    """``(connection, project, a sample of items, their photos, a sample of claim ids)``."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn, uuid.UUID(handle['project']), handle['items'], handle['photos'], handle['ids']


def _plan(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    sql = statement.text
    for name in params:
        sql = sql.replace(f':{name}', f'%({name})s')
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, params).fetchall())


def _no_seq_scan_of_big_tables(plan: str) -> None:
    for table in BIG:
        assert not re.search(rf'Seq Scan on {table}\b', plan), plan


def test_the_question_of_the_periodic_check_reads_the_project_index_of_the_readings(
    world: Any, pg: Any
) -> None:
    """The check asks of a library that is off, which holds no reading: its index range is empty however many
    its neighbour holds. (A project holding half of the table finds a row in the first page of a sequential scan,
    which is the cheaper plan there and not the question.)"""
    conn, _project, _items, _photos, _ids = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as admin:
        empty = make_project(admin, f'itpurge-off-{uuid.uuid4().hex[:8]}')
    plan = _plan(conn, repo.READINGS_LEFT, {'project': empty})
    assert 'Limit' in plan, plan
    assert 'ix_box_texts_project_id' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_page_of_photos_reads_the_project_photo_index(world: Any) -> None:
    conn, project, _items, _photos, _ids = world
    plan = _plan(conn, repo.PHOTO_PAGE, {'project': project, 'after': 0, 'limit': 1000})
    assert 'ix_photos_project_photo' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_scope_reads_the_items_of_the_photos_then_their_class_and_proposal(
    world: Any,
) -> None:
    conn, project, _items, photos, _ids = world
    for classes in ([], ['car', 'truck']):
        plan = _plan(
            conn,
            repo.SCOPED_ITEMS,
            {'project': project, 'photos': photos, 'classes': classes},
        )
        assert 'ix_items_photo_key' in plan, plan
        _no_seq_scan_of_big_tables(plan)
        # project_classes is not listed: a project's class list is tens of rows, and PostgreSQL reads
        # such a table by a sequential scan by design.
        for table in ('item_state', 'detections'):
            assert not re.search(rf'Seq Scan on {table}\b', plan), plan
    # The world holds a detection and a class for each of 100,000 items, ``car`` and ``truck`` a
    # quarter of the classes and a thirtieth of the proposal names each. The three tests of a class are
    # ``EXISTS`` branches of one ``OR``, which the planner may turn into a hashed sub-plan: that reads
    # every detection or item of the project in those classes once per chunk of photos. The chunk's
    # items (``ix_items_photo_key``) must instead probe each branch by their own key: the class of an
    # item by its primary key (or by ``ix_item_state_project_key``, project then item: the same one-row probe),
    # its detection by ``uq_detections_item_analyser``, the claims of its
    # photo by ``ix_claims_photo``. The indexes led by project and class (``ix_item_state_class_updated``,
    # ``ix_detections_class_name``) would read the project's whole share of the class.
    assert 'hashed SubPlan' not in plan, plan
    assert 'pk_item_state' in plan or 'ix_item_state_project_key' in plan, plan
    assert 'uq_detections_item_analyser' in plan, plan
    assert 'ix_claims_photo' in plan, plan
    assert 'ix_item_state_class_updated' not in plan, plan
    assert 'ix_detections_class_name' not in plan, plan


def test_the_items_that_hold_a_reading_are_found_by_the_item_key_indexes(world: Any) -> None:
    conn, project, items, _photos, _ids = world
    plan = _plan(conn, repo.AFFECTED_ITEMS, {'project': project, 'items': items})
    for index in ('pk_items', 'uq_region_boxes_item_box', 'uq_box_state_item_box'):
        assert index in plan, plan
    assert 'ix_claims_photo' in plan, plan
    assert 'ix_text_lines_item_key' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_delete_of_crop_lines_reads_the_item_index(world: Any) -> None:
    conn, project, items, _photos, _ids = world
    plan = _plan(conn, repo.DELETE_CROP_LINES, {'project': project, 'items': items})
    assert 'ix_text_lines_item_key' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_delete_of_readings_reads_the_boxes_of_the_items(world: Any) -> None:
    conn, project, items, _photos, _ids = world
    plan = _plan(conn, repo.DELETE_BOX_TEXTS, {'project': project, 'items': items})
    assert 'uq_region_boxes_item_box' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_counts_of_a_chunk_read_by_item_keys(world: Any) -> None:
    conn, project, items, photos, _ids = world
    plan = _plan(
        conn,
        repo.CHUNK_COUNTS,
        {'project': project, 'photos': photos, 'items': items},
    )
    assert 'ix_claims_photo' in plan, plan
    assert 'ix_text_lines_item_key' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_claims_that_hold_a_reading_are_read_by_the_photo_index(world: Any) -> None:
    conn, project, items, photos, _ids = world
    plan = _plan(conn, claim_repo.HOLDING, {'project': project, 'photos': photos, 'items': items})
    assert 'ix_claims_photo' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_scope_of_a_claim_probes_its_item_by_the_photo(world: Any) -> None:
    conn, project, items, photos, _ids = world
    statement = text(
        'SELECT c.claim_id FROM claims c WHERE c.project_id = :project '
        'AND c.photo_key = ANY(CAST(:photos AS bigint[])) AND ' + claim_repo.IN_SCOPE
    )
    plan = _plan(conn, statement, {'project': project, 'photos': photos, 'items': items})
    assert 'ix_claims_photo' in plan, plan
    assert 'ix_items_photo_key' in plan or 'pk_items' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_a_claim_is_inserted_again_from_its_stored_row(world: Any) -> None:
    conn, _project, _items, _photos, _ids = world
    plan = _plan(conn, claim_repo.INSERT_AGAIN, {'rows': Jsonb([])})
    assert 'Insert on claims' in plan, plan


def test_the_withdraws_of_claims_read_the_withdraw_index(world: Any) -> None:
    conn, project, _items, _photos, ids = world
    plan = _plan(conn, claim_repo.WITHDRAWS_OF, {'project': project, 'ids': ids})
    assert 'uq_claims_withdraws' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_delete_of_claims_reads_the_primary_key(world: Any) -> None:
    conn, project, _items, _photos, ids = world
    plan = _plan(conn, claim_repo.DELETE_BY_ID, {'project': project, 'ids': ids})
    assert 'pk_claims' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_retention_probe_reads_the_runs_of_the_project_by_their_start(world: Any) -> None:
    conn, project, _items, _photos, _ids = world
    plan = _plan(conn, repo.RUN_BEFORE, {'project': project, 'days': 30})
    assert 'ix_region_text_runs_project' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_items_read_before_the_bound_are_found_by_the_item_key_and_the_run_key(
    world: Any,
) -> None:
    conn, project, items, _photos, _ids = world
    plan = _plan(conn, repo.ITEMS_READ_BEFORE, {'project': project, 'items': items, 'days': 30})
    for index in ('pk_items', 'uq_region_boxes_item_box'):
        assert index in plan, plan
    _no_seq_scan_of_big_tables(plan)

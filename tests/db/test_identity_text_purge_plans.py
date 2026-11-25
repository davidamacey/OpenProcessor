"""Plans of the statements that take text on an object out of the stored rows (pending the wave run:
needs PostgreSQL 18 and a library of 100,000 photos, one item and one box each, one whole-photo line
and one reading per photo, a text claim on one photo in a hundred, and a neighbour project beside it).

Every statement is a module constant of ``src/db/repos/identity_text_purge.py`` or
``identity_text_claims.py``, explained as the owner role with the planner at its defaults. The plan must
name the index of the statement and hold no sequential scan of a large table.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse, boxes, claims, library, neighbour
from _research_seed import make_project
from _storage_seed import analyser

from src.db.repos import identity_text_claims as claim_repo, identity_text_purge as repo


pytestmark = pytest.mark.db

BIG = ('photos', 'items', 'region_boxes', 'box_state', 'box_texts', 'text_lines', 'claims')
SAMPLE = 1000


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
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        'subject_crop_id, subject_box_id, subject_bbox, subject_frame, payload) '
        "SELECT project_id, 'human', 'api', 'box_created', 'box', photo_key, crop_id, 'b9', "
        '\'{0.1,0.1,0.5,0.5}\'::real[], 1, \'{"text": "TYPED"}\'::jsonb FROM items '
        'WHERE project_id = %s AND item_key %% 100 = 0 ORDER BY item_key',
        (project,),
    )


@pytest.fixture(scope='module')
def world(pg: Any):
    """``(connection, project, a sample of items, their photos, a sample of claim ids)``."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'itpurge-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        det = analyser(conn, 'region_stage', 'region', '1')
        boxes(conn, project, det)
        claims(conn, project)
        reader = analyser(conn, 'text_reader', 'reader', '1')
        _seed_text(conn, project, reader)
        other = neighbour(conn)
        boxes(conn, other, det)
        _seed_text(conn, other, reader)
        analyse(
            conn,
            'photos',
            'items',
            'region_boxes',
            'box_state',
            'box_texts',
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
        yield conn, project, items, photos, ids


def _plan(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    sql = statement.text
    for name in params:
        sql = sql.replace(f':{name}', f'%({name})s')
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + sql, params).fetchall())


def _no_seq_scan_of_big_tables(plan: str) -> None:
    for table in BIG:
        assert not re.search(rf'Seq Scan on {table}\b', plan), plan


def test_the_scrub_reads_the_photo_index_of_the_lines_and_the_box_key(world: Any) -> None:
    conn, project, items, _photos, _ids = world
    plan = _plan(
        conn,
        repo.DROP_OVERLAPPING_LINES,
        {'items': items, 'project': project, 'share': repo.LINE_OVERLAP},
    )
    assert 'ix_text_lines_photo_key' in plan, plan
    assert 'uq_box_state_item_box' in plan, plan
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
        for table in ('item_state', 'detections', 'project_classes'):
            assert not re.search(rf'Seq Scan on {table}\b', plan), plan
    # The three tests of a class are ``EXISTS`` branches of one ``OR``, so the planner hashes each as a
    # sub-plan instead of probing it per item: the class of an item (item_state by project and class,
    # ``ix_item_state_class_updated``), a detector proposal (``ix_detections_class_name``) and a claim
    # that named the class (``ix_claims_photo``, by the photo of the item). Every one is an index scan
    # bounded by the project and the photo keys of the chunk; the items come from ``ix_items_photo_key``.
    # The names are those the planner picks for this library (few class holders), not a promise of
    # which key leads; the guard is that none of the three reads its table sequentially.
    assert 'ix_item_state_class_updated' in plan, plan
    assert 'ix_detections_class_name' in plan, plan
    assert 'ix_claims_photo' in plan, plan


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
        {'project': project, 'photos': photos, 'items': items, 'share': repo.LINE_OVERLAP},
    )
    assert 'ix_claims_photo' in plan, plan
    assert 'ix_text_lines_photo_key' in plan, plan
    assert 'ix_text_lines_item_key' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_claims_that_hold_a_reading_are_read_by_the_photo_index(world: Any) -> None:
    conn, project, items, photos, _ids = world
    plan = _plan(conn, claim_repo.HOLDING, {'project': project, 'photos': photos, 'items': items})
    assert 'ix_claims_photo' in plan, plan
    _no_seq_scan_of_big_tables(plan)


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

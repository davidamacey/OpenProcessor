"""Plans of the viewer's and the compare view's reads, as the application role (plan 17 sections 4 and 5; pending the
wave run: needs PostgreSQL 18).

Two projects of ``ROWS`` photos each side by side, so a project filter is selective; every photo has two faces, a
detection, a state row and a signals row. Each statement is the one the code sends
(``src.db.repos.library_focus_reads``, ``library_compare_reads``, ``photo_reads.PHOTO_SOURCES_SQL``), explained as the
application role bound to the first project, for the ``COMPARE`` photos a compare view reads at most. Pass rule: the
plan names its index, holds no sequential scan of a large table, and reads a few rows per photo.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
import test_redact_box_plans as plans
from _app_plan import rows_read
from _item_read_support import new_project, seed_items
from _site_plan import plan_tree

from src.db.repos import (
    library_compare_reads as compare_reads,
    library_focus_reads as focus_reads,
    photo_reads,
)


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.db

ROWS = 20_000
COMPARE = 4
SMALL = 40 * COMPARE
"""Rows a compare read may touch: a few per photo."""


def _seed(conn: psycopg.Connection[Any], project: uuid.UUID) -> list[int]:
    seed_items(conn, project, ROWS)
    face_analyser = seed.analyser(conn, 'face_detector', 'plans.viewer.faces', '1')
    detector = seed.analyser(conn, 'detector', 'plans.viewer.detector', '1')
    for side in (40, 90):
        conn.execute(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, sharpness, side_px) '
            "SELECT project_id, photo_key, gen_random_uuid(), %s, '{0.4,0.4,0.6,0.6}', %s, %s "
            'FROM photos WHERE project_id = %s',
            (face_analyser, float(side), side, project),
        )
    conn.execute(
        'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name, confidence) '
        "SELECT project_id, photo_key, item_key, %s, '{0.1,0.1,0.5,0.6}', 'car', 0.9 FROM items WHERE project_id = %s",
        (detector, project),
    )
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        'SELECT photo_key, project_id, now(), 1, now() FROM photos WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, exposure) '
        'SELECT photo_key, project_id, %s, 120.0, 0.05 FROM photos WHERE project_id = %s',
        (face_analyser, project),
    )
    return [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (project, COMPARE),
        )
    ]


@pytest.fixture(scope='module')
def world(
    pg: Any,
) -> Iterator[tuple[psycopg.Connection[Any], uuid.UUID, list[int], list[uuid.UUID]]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        a, b = new_project(conn), new_project(conn)
        keys = _seed(conn, a)
        _seed(conn, b)
        for table in ('photos', 'items', 'faces', 'detections', 'photo_state', 'photo_signals'):
            conn.execute(f'VACUUM ANALYZE {table}')  # nosec B608  fixed names
        ids = [
            r[0]
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE photo_key = ANY(%s) ORDER BY photo_key', (keys,)
            )
        ]
        yield conn, a, keys, ids


def test_the_faces_of_a_compare_are_read_by_the_photo_key_index(world: Any) -> None:
    conn, project, keys, _ids = world
    plan = plan_tree(
        conn,
        plans._psycopg(focus_reads.FOCUS_FACES_SQL),
        {'project': project, 'keys': keys},
        project=project,
    )
    plans._uses(plan, 'ix_faces_photo_key', 'faces')
    assert rows_read(plan, 'faces') <= SMALL


def test_the_main_subjects_of_a_compare_are_read_by_the_photo_key_index(world: Any) -> None:
    conn, project, keys, _ids = world
    plan = plan_tree(
        conn,
        plans._psycopg(focus_reads.MAIN_SUBJECT_SQL),
        {'project': project, 'keys': keys},
        project=project,
    )
    plans._uses(plan, 'ix_detections_photo_key', 'detections')
    assert rows_read(plan, 'detections') <= SMALL


def test_the_state_and_signals_of_a_compare_are_read_by_their_primary_keys(world: Any) -> None:
    conn, project, keys, _ids = world
    plan = plan_tree(
        conn,
        plans._psycopg(compare_reads.COMPARE_STATE_SQL),
        {'project': project, 'keys': keys},
        project=project,
    )
    plans._uses(plan, 'pk_photo_state|photo_state_pkey', 'photo_state')
    plans._uses(plan, 'pk_photo_signals|photo_signals_pkey', 'photo_signals')
    assert rows_read(plan, 'photo_state') <= SMALL


def test_the_photos_of_a_compare_are_read_by_the_public_id_index(world: Any) -> None:
    conn, project, _keys, ids = world
    plan = plan_tree(
        conn,
        plans._psycopg(photo_reads.PHOTO_SOURCES_SQL),
        {'project': project, 'ids': ids},
        project=project,
    )
    plans._uses(plan, 'uq_photos_image_id', 'photos')
    assert rows_read(plan, 'photos') <= SMALL

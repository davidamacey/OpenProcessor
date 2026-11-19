"""Plans of the state writer's statements (pending the wave run: needs PostgreSQL 18).

Each statement of ``store_states`` and the compactor's batch read names an index of 15a section 2.6 and
holds no sequential scan of its large table. Following ``test_events_cursor.py`` and chapter 2's rule
(INTERFACE section 10.8): when ``OP_CH2_SEED_PROJECT`` names a project, the plans are read against that
project's tables as the harness owner role (no set-up, no clean-up, planner settings untouched, so a
real sequential scan shows); otherwise the test builds a small project and sets ``enable_seqscan = off``.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _research_seed import make_project
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from src.db.models.item_state import BoxStateRow, ItemStateRow
from src.db.models.photos import Photo
from src.db.repos import state as state_repo, sum_compact, upserts
from src.db.repos.upserts import any_of


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, project id)``: the harness project of the gate, or a small one of our own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        project = make_project(conn, f'plan-{uuid.uuid4().hex[:8]}')
        detector = seed.analyser(conn)
        for n in range(3):
            photo = seed.photo(conn, project, f'p{n}')
            item = seed.item(conn, project, photo, f'i{n}')
            seed.detection(conn, project, photo, item, detector)
        conn.execute('ANALYZE')
        conn.execute('SET enable_seqscan = off')
        yield conn, project


def explain(conn: Any, statement: Any, params: dict[str, Any] | None = None) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = conn.execute('EXPLAIN ' + str(compiled), {**compiled.params, **(params or {})})
    return '\n'.join(r[0] for r in plan.fetchall())


def assert_indexed(plan: str, index: str) -> None:
    assert index in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_item_upsert_arbitrates_on_the_primary_key(planner) -> None:
    conn, project = planner
    row = dict.fromkeys(('item_key', 'project_id'))
    row.update(item_key=1, project_id=project)
    plan = next(  # the statement upsert_returning builds for one chunk
        explain(conn, s)
        for s in upserts._statements(
            ItemStateRow,
            [row],
            key=('item_key',),
            no_compare=('updated_at',),
            set_extra=None,
            guard=None,
        )
    )
    assert 'Conflict Arbiter Indexes: pk_item_state' in plan, plan


def test_the_box_upsert_arbitrates_on_the_item_and_box_key(planner) -> None:
    conn, project = planner
    row = {'item_key': 1, 'box_id': 'b1', 'project_id': project}
    plan = next(
        explain(conn, s)
        for s in upserts._statements(
            BoxStateRow,
            [row],
            key=('item_key', 'box_id'),
            no_compare=(),
            set_extra=None,
            guard=None,
        )
    )
    assert 'Conflict Arbiter Indexes: uq_box_state_item_box' in plan, plan


def test_the_tally_context_reads_photos_by_primary_key(planner) -> None:
    conn, project = planner
    if not SEED_PROJECT:
        # on three rows the primary key and X12 (project_id, storage_key, photo_key) cost the same and
        # the planner may take either; a few thousand rows make the primary key the only cheap read
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source) SELECT %s, gen_random_uuid(), decode(md5(n::text), 'hex'), "
            "'bulk/' || n, 10, 640, 480, 1, 'gpu', 'test' FROM generate_series(1, 5000) AS n",
            (project,),
        )
        conn.execute('ANALYZE photos')
    statement = select(Photo.photo_key, Photo.source).where(any_of(Photo.photo_key, [1, 2, 3]))
    assert_indexed(explain(conn, statement), 'pk_photos')


def test_the_sort_column_sync_updates_items_by_primary_key(planner) -> None:
    conn, _project = planner
    plan = explain(conn, state_repo._SYNC_SORT, {'keys': [1, 2], 'areas': [1, 2], 'ranks': [1, 1]})
    assert 'pk_items' in plan, plan


def test_stale_boxes_are_found_through_the_item_and_box_key(planner) -> None:
    conn, _project = planner
    plan = explain(
        conn, state_repo._STALE_BOXES, {'items': [1], 'keep_items': [1], 'keep_boxes': ['b1']}
    )
    assert 'uq_box_state_item_box' in plan, plan


def test_the_vanished_items_of_a_photo_are_found_by_the_photo_index(planner) -> None:
    conn, _project = planner
    statement = select(ItemStateRow.item_key).where(any_of(ItemStateRow.photo_key, [1, 2]))
    assert_indexed(explain(conn, statement), 'ix_item_state_photo_rank')


def test_the_one_delta_insert_reads_no_table(planner) -> None:
    conn, project = planner
    plan = explain(
        conn,
        state_repo._INSERT_DELTAS,
        {
            'p': project, 'kind': [1], 'n': [1], 'm1': [None], 'm2': [None], 'm3': [None], 'm4': [None],
            **{name: [None] for name, _ in state_repo._DELTA_COLUMNS},
        },
    )  # fmt: skip
    assert 'Seq Scan' not in plan, plan
    assert 'Insert on sum_deltas' in plan


def test_objects_of_a_detector_use_the_detector_index(planner) -> None:
    conn, project = planner
    statement = select(ItemStateRow.item_key).where(
        ItemStateRow.project_id == project, ItemStateRow.detector_analyser_id == 3
    )
    assert_indexed(explain(conn, statement), 'ix_item_state_detector')


def test_the_compactors_batch_read_uses_the_delta_primary_key(planner) -> None:
    conn, project = planner
    plan = explain(
        conn,
        sum_compact_batch_read(),
        {'p': project, 'batch': 10},
    )
    assert_indexed(plan, 'pk_sum_deltas')


def sum_compact_batch_read() -> Any:
    """The ``batch`` CTE of the compactor, on its own: the statement's first read of ``sum_deltas``."""
    from sqlalchemy import bindparam, text
    from sqlalchemy.dialects.postgresql import UUID

    sql = sum_compact.compact_sql().split('), moved AS (')[0].removeprefix('WITH batch AS (')
    return text(sql).bindparams(bindparam('p', type_=UUID(as_uuid=True)))

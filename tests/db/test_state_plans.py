"""Plans of the state writer's statements (pending the wave run: needs PostgreSQL 18).

Each statement of ``store_states`` and the compactor's batch read names an index of 15a section 2.6 and
holds no sequential scan of its large table. Following ``test_events_cursor.py`` and chapter 2's rule
(INTERFACE section 10.8): when ``OP_CH2_SEED_PROJECT`` names a project, the plans are read against that
project's tables as the harness owner role (no set-up, no clean-up); otherwise the test builds a
project of ``PLAN_ROWS`` objects beside another's. The planner keeps its defaults either way, so a
real sequential scan shows.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import PLAN_ROWS, new_project, seed_items
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from src.db.models.item_state import BoxStateRow, ItemStateRow
from src.db.models.photos import Photo
from src.db.repos import state as state_repo, sum_compact, upserts
from src.db.repos.upserts import any_of


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    projects = [new_project(conn), new_project(conn)]
    for owned in projects:
        seed_items(conn, owned, PLAN_ROWS)
    project = projects[1]
    # a box per object, and the deltas the compactor has not yet folded (it folds at 10,000)
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, ordinal) '
        "SELECT project_id, item_key, 'b1', '{0,0,1,1}', 'detected', 0 FROM item_state "
        'WHERE project_id = ANY(%s)',
        (projects,),
    )
    # a deployment of 200 more projects, each with its own unfolded deltas
    conn.execute(
        "INSERT INTO project_slugs (slug) SELECT 'bulk-' || g FROM generate_series(1, 200) g"
    )
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) SELECT gen_random_uuid(), 'bulk-' || g, "
        "'bulk-' || g, 'active', 'projects/bulk-' || g, "
        "'bulk-' || g || '__', 'bulk-' || g, 'test' FROM generate_series(1, 200) g"
    )
    conn.execute(
        'INSERT INTO sum_deltas (project_id, kind, n) SELECT p.id, 1, 1 FROM projects p, '
        "generate_series(1, 250) WHERE p.id = ANY(%s) OR p.slug LIKE 'bulk-%%'",
        (projects,),
    )
    detector = seed.analyser(conn)
    # the partial detector index holds the 1 % of objects a detector gave a box to
    conn.execute(
        'UPDATE item_state SET detector_analyser_id = %s WHERE project_id = %s '
        'AND item_key %% 100 = 0',
        (detector, project),
    )
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'sum_items',
        'box_state',
        'sum_deltas',
        'projects',
    ),
)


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
        yield conn, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def explain(conn: Any, statement: Any, params: dict[str, Any] | None = None) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = app_explain(conn, 'EXPLAIN ' + str(compiled), {**compiled.params, **(params or {})})
    return '\n'.join(r[0] for r in plan.fetchall())


def assert_indexed(plan: str, index: str) -> None:
    assert index in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_item_upsert_arbitrates_on_the_primary_key(planner) -> None:
    conn, project = planner
    plan = explain(  # the statement upsert_returning sends for every chunk of item_state rows
        conn,
        upserts.returning_statement(
            ItemStateRow,
            ['item_key', 'project_id'],
            key=('item_key',),
            no_compare=('updated_at',),
            returning={'k': 'new.item_key'},
        ),
        {'rows': json.dumps([{'item_key': 1, 'project_id': str(project)}])},
    )
    assert 'Conflict Arbiter Indexes: pk_item_state' in plan, plan


def test_the_box_upsert_arbitrates_on_the_item_and_box_key(planner) -> None:
    conn, project = planner
    plan = explain(
        conn,
        upserts.returning_statement(
            BoxStateRow,
            ['item_key', 'box_id', 'project_id'],
            key=('item_key', 'box_id'),
            no_compare=(),
            returning={'k': 'new.item_key'},
        ),
        {'rows': json.dumps([{'item_key': 1, 'box_id': 'b1', 'project_id': str(project)}])},
    )
    assert 'Conflict Arbiter Indexes: uq_box_state_item_box' in plan, plan


def test_the_tally_context_reads_photos_by_primary_key(planner) -> None:
    conn, _project = planner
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
    detector = conn.execute(
        'SELECT detector_analyser_id FROM item_state WHERE project_id = %s '
        'AND detector_analyser_id IS NOT NULL LIMIT 1',
        (project,),
    ).fetchone()[0]
    statement = select(ItemStateRow.item_key).where(
        ItemStateRow.project_id == project, ItemStateRow.detector_analyser_id == detector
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


@pytest.mark.skipif(bool(SEED_PROJECT), reason='the gate seed is the backlog this test builds')
def test_a_backlog_that_is_most_of_the_delta_log_is_still_read_by_the_primary_key(planner) -> None:
    # a rebuild, a bulk import or a stopped compactor leaves one project holding most of the log: a
    # scan of the heap would then start at its head, where the batches the compactor already deleted
    # leave dead rows, and every batch would read past them; the index skips them
    conn, _ = planner
    backlog = new_project(conn)
    conn.execute(
        'INSERT INTO sum_deltas (project_id, kind, n) SELECT %s, 1 + g %% 10, 1 '
        'FROM generate_series(1, 200000) g',
        (backlog,),
    )
    conn.execute('ANALYZE sum_deltas')
    plan = explain(conn, sum_compact_batch_read(), {'p': backlog, 'batch': 10_000})
    assert_indexed(plan, 'pk_sum_deltas')


def sum_compact_batch_read() -> Any:
    """The ``batch`` CTE of the compactor, on its own: the statement's first read of ``sum_deltas``."""
    from sqlalchemy import bindparam, text
    from sqlalchemy.dialects.postgresql import UUID

    sql = sum_compact.compact_sql().split('), moved AS (')[0].removeprefix('WITH batch AS (')
    return text(sql).bindparams(bindparam('p', type_=UUID(as_uuid=True)))

"""Plans of the re-run statements (pending the wave run: needs PostgreSQL 18).

At the size a library holds (``_plan_seed``: a project of 100,000 photos beside another's, analysed,
no planner option set) each statement of a re-run names its index: the delete of a photo's earlier
detections reads ``ix_detections_photo_key``; the reset of region results writes by the primary key of
``item_region_results``; the open-vocabulary drain reads the open ledger entries by
``ix_analysis_ledger_open``; the photo lookup by wire id reads ``uq_photos_image_id``; the locked count of
a scope reads ``item_state`` by ``ix_item_state_photo_rank`` and holds no sequential scan of it. When
``OP_CH2_SEED_PROJECT`` names a project its tables are read as they are.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse, boxes, detections_and_results, ledger, library, neighbour
from _site_plan import plan_of
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text

from src.config import RegionStatus
from src.db.queries.rerun_locks import locked_count_statement
from src.db.repos import rerun_reads, rerun_writes


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
BATCH = 64


class Planned:
    def __init__(self, conn: Any, project: uuid.UUID, det: int) -> None:
        self.conn, self.project, self.det = conn, project, det


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    from _research_seed import make_project

    project = make_project(conn, f'rr-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    det = detections_and_results(conn, project)
    boxes(conn, project, det)
    ledger(conn, project, det, 'open_vocab', open_every=20)
    conn.execute("UPDATE analysis_ledger SET state = 'pending' WHERE photo_key % 20 = 1")
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome) '
        "SELECT item_key, project_id, 'classifier', %s, 'model' FROM items WHERE project_id = %s",
        (det, project),
    )
    neighbour(conn, results=True)
    # a frozen test set: with no held-out row the partial index of protected items looks empty to the planner
    conn.execute('UPDATE item_state SET holdout = true WHERE item_key % 5 = 0')
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome) '
        "SELECT item_key, project_id, 'vlm', %s, 'matched' FROM items ORDER BY item_key",
        (det,),
    )
    analyse(
        conn,
        'photos',
        'items',
        'item_state',
        'detections',
        'item_region_results',
        'analysis_ledger',
        'box_state',
        'class_opinions',
    )
    return {'project': str(project), 'det': det}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos', 'items', 'item_state', 'detections', 'item_region_results', 'analysis_ledger',
        'box_state', 'region_boxes', 'analysers', 'class_opinions',
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def planned(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            project = row[0]
            found = conn.execute(
                'SELECT analyser_id FROM detections WHERE project_id = %s LIMIT 1', (project,)
            ).fetchone()
            assert found, 'the seed project has no detection'
            det = found[0]
        else:
            handle = seed_handle(pg, PG_SEED)
            project, det = uuid.UUID(handle['project']), handle['det']
        yield Planned(conn, project, det)


def photo_keys(p: Planned, n: int = BATCH) -> list[int]:
    return [
        r[0]
        for r in p.conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (p.project, n),
        )
    ]


def item_keys(p: Planned, n: int = 500) -> list[int]:
    return [
        r[0]
        for r in p.conn.execute(
            'SELECT item_key FROM items WHERE project_id = %s ORDER BY item_key LIMIT %s',
            (p.project, n),
        )
    ]


def test_the_delete_of_a_photos_earlier_detections_reads_the_photo_index(planned: Planned) -> None:
    plan = plan_of(
        planned.conn,
        rerun_writes._DELETE,
        {'keys': photo_keys(planned), 'ids': [planned.det], 'keep': []},
    )
    assert 'ix_detections_photo_key' in plan, plan
    assert 'Seq Scan on detections' not in plan, plan


def test_the_reset_of_region_results_writes_by_the_primary_key(planned: Planned) -> None:
    plan = plan_of(
        planned.conn,
        rerun_writes._RESET,
        {
            'keys': item_keys(planned),
            'project': planned.project,
            'analyser': planned.det,
            'status': RegionStatus.PENDING_DETECTION.value,
        },
    )
    assert 'pk_item_region_results' in plan, plan
    assert 'Seq Scan on item_region_results' not in plan, plan


def test_the_open_vocabulary_drain_reads_the_open_ledger_entries(planned: Planned) -> None:
    plan = plan_of(
        planned.conn,
        text(
            'SELECT p.photo_key, p.image_id, p.storage_key FROM analysis_ledger l '
            'JOIN photos p ON p.photo_key = l.photo_key '
            'WHERE l.project_id = :project AND l.kind = :kind AND l.state = ANY(:states) '
            'AND l.photo_key > :after ORDER BY l.photo_key LIMIT :n'
        ),
        {
            'project': planned.project,
            'kind': 'open_vocab',
            'states': ['pending'],
            'after': 0,
            'n': 500,
        },
    )
    assert 'ix_analysis_ledger_open' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan


def test_the_photo_lookup_by_wire_id_reads_the_unique_index(planned: Planned) -> None:
    ids = [
        r[0]
        for r in planned.conn.execute(
            'SELECT image_id FROM photos WHERE project_id = %s LIMIT %s', (planned.project, BATCH)
        )
    ]
    plan = plan_of(
        planned.conn,
        text(
            'SELECT p.photo_key, p.image_id, p.storage_key FROM photos p '
            'WHERE p.project_id = :project AND p.image_id = ANY(CAST(:ids AS uuid[])) '
            'ORDER BY p.photo_key'
        ),
        {'project': planned.project, 'ids': ids},
    )
    assert 'uq_photos_image_id' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_the_locked_count_of_a_scope_reads_the_items_of_the_photos_by_their_index(
    planned: Planned,
) -> None:
    plan = plan_of(planned.conn, locked_count_statement(), {'keys': photo_keys(planned)})
    assert 'ix_item_state_photo_rank' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan


def test_the_items_of_a_photo_for_an_open_vocabulary_pass_read_the_photo_index(
    planned: Planned,
) -> None:
    plan = plan_of(
        planned.conn,
        text(rerun_reads._ITEMS_OF_PHOTO),
        {'photo': photo_keys(planned, 1)[0], 'set': 'street'},
    )
    assert 'ix_item_state_photo_rank' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'Seq Scan on detections' not in plan, plan


def test_the_holdout_read_of_attach_reads_the_items_by_their_key(planned: Planned) -> None:
    plan = plan_of(planned.conn, rerun_writes._HELD_OUT, {'keys': item_keys(planned, BATCH)})
    assert 'pk_item_state' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan


def test_the_delete_of_the_classifiers_opinions_reads_both_tables_by_item_key(
    planned: Planned,
) -> None:
    plan = plan_of(
        planned.conn, rerun_writes._DELETE_CLASSIFIER, {'keys': item_keys(planned, BATCH)}
    )
    assert 'pk_class_opinions' in plan, plan
    assert 'Seq Scan on class_opinions' not in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan


def test_the_read_of_the_opinions_of_held_out_items_reads_them_by_item_key(
    planned: Planned,
) -> None:
    plan = plan_of(planned.conn, rerun_writes._OPINION_SOURCES, {'keys': item_keys(planned, BATCH)})
    assert 'pk_class_opinions' in plan, plan
    assert 'Seq Scan on class_opinions' not in plan, plan

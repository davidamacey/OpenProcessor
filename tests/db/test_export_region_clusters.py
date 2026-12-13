"""The region manifest carries each box's cluster from the serving partition (pending the wave run).

A project of 30,000 photos with one item and one box each (2/3 of them in the manifest: ``detected``
and ``false_positive`` items; the third is ``no_region_visible`` with no box). The served region-box
partition places the boxes in five clusters, leaves every seventh unassigned and every eleventh
without a membership; eight earlier runs of the same boxes (all in one other cluster) stay stored
beside it, so the table is the size a project with a run history holds and a box read that walks
the table shows in its plan. The planner is left at its defaults.
"""

from __future__ import annotations

import math
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import new_project, seed_items
from _research_seed import add_cluster, make_identity, make_partition, primary_field
from _vector_world import _seed_boxes
from fixtures.job_rows import create_default_vector_tables
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import event

from src.db.engine import current_async_engine
from src.db.repos import export_reads as repo, region_cluster_reads as reads
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 30_000
HISTORY = 8
CLUSTERS = 5


def _seed_partitions(conn: Any, project: uuid.UUID) -> tuple[uuid.UUID, list[uuid.UUID], uuid.UUID]:
    """The served partition, its five clusters and the cluster every older run puts every box in."""
    uids = [make_identity(conn, project, 'region_box') for _ in range(CLUSTERS)]
    stale = make_identity(conn, project, 'region_box')
    serving = make_partition(conn, project, target='region_box')
    for number, uid in enumerate(uids, start=1):
        add_cluster(conn, serving, uid, number)
    conn.execute(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, state, '
        'score) SELECT %s, %s, box_key, CASE WHEN box_key %% 7 = 0 THEN NULL '
        'ELSE (%s::uuid[])[box_key %% %s + 1] END, '
        "CASE WHEN box_key %% 7 = 0 THEN 'unassigned' ELSE 'assigned' END, 0.5 "
        'FROM box_state WHERE project_id = %s AND box_key IS NOT NULL AND box_key %% 11 <> 0',
        (serving, project, uids, CLUSTERS, project),
    )
    conn.execute(
        "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
        (serving,),
    )
    for _ in range(HISTORY):
        older = make_partition(conn, project, target='region_box')
        add_cluster(conn, older, stale)
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
            "state, score) SELECT %s, %s, box_key, %s, 'assigned', 0.5 FROM box_state "
            'WHERE project_id = %s AND box_key IS NOT NULL',
            (older, project, stale, project),
        )
        conn.execute(
            "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
            (older,),
        )
    conn.execute(
        'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
        "serving_partition_id, updated_by) VALUES (%s, 'region_box', 'class', %s, %s, 'test')",
        (project, primary_field(conn, project, 'box'), serving),
    )
    return serving, uids, stale


def _seed_project(conn: Any, photos: int) -> uuid.UUID:
    project = new_project(conn)
    seed_items(conn, project, photos)
    _seed_boxes(conn, project)
    conn.execute(
        'UPDATE item_state SET region_status = CASE item_key %% 3 WHEN 0 THEN %s WHEN 1 THEN %s '
        'ELSE %s END WHERE project_id = %s',
        ('detected', 'false_positive', 'no_region_visible', project),
    )
    conn.execute(
        "UPDATE box_state b SET state = 'false_positive' FROM item_state s WHERE s.item_key = b.item_key "
        "AND s.region_status = 'false_positive' AND b.project_id = %s",
        (project,),
    )
    conn.execute(
        'DELETE FROM box_state b USING item_state s WHERE s.item_key = b.item_key '
        "AND s.region_status = 'no_region_visible' AND b.project_id = %s",
        (project,),
    )
    return project


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = _seed_project(conn, PHOTOS)
    serving, uids, stale = _seed_partitions(conn, project)
    # vacuum, not only analyse: the planner's page and visibility numbers are then the settled
    # ones, not whatever autovacuum has reached when the plan test runs
    for table in ('cluster_memberships', 'box_state', 'item_state'):
        conn.execute(f'VACUUM (ANALYZE) {table}')
    return {
        'project': str(project),
        'serving': str(serving),
        'uids': [str(uid) for uid in uids],
        'stale': str(stale),
    }


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'sum_items',
        'region_boxes',
        'box_state',
        'cluster_memberships',
    ),
)


@pytest.fixture(scope='module')
def world(pg: Any) -> tuple[Any, uuid.UUID, uuid.UUID, list[uuid.UUID], uuid.UUID]:
    """``(pg, project, serving partition, the served clusters, the older runs' cluster)``."""
    handle = seed_handle(pg, PG_SEED)
    return (
        pg,
        uuid.UUID(handle['project']),
        uuid.UUID(handle['serving']),
        [uuid.UUID(uid) for uid in handle['uids']],
        uuid.UUID(handle['stale']),
    )


@pytest.fixture(scope='module')
def unclustered(pg: Any) -> uuid.UUID:
    """A project whose boxes have no run served at all."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return _seed_project(conn, 300)


async def _write(project: uuid.UUID, path: Path) -> int:
    async with async_session_factory()() as session, project_tx(session, project):
        return await repo.write_region_manifest(
            session,
            project,
            path,
            statuses=('detected', 'false_positive'),
            empty_statuses=('no_region_visible',),
            excluded_detector_ids=(),
            empty_bg_ratio=0.0,
            sample_seed=1,
        )


def _box_keys(pg: Any, project: uuid.UUID) -> dict[int, int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return dict(
            conn.execute(
                'SELECT item_key, box_key FROM box_state WHERE project_id = %s', (project,)
            ).fetchall()
        )


def _expected(box_key: int, uids: list[uuid.UUID]) -> str | None:
    """The seed's rule: every eleventh box has no membership, every seventh is unassigned."""
    if box_key % 11 == 0 or box_key % 7 == 0:
        return None
    return str(uids[box_key % CLUSTERS])


@pytest.mark.asyncio
async def test_each_box_of_the_manifest_carries_its_cluster_from_the_serving_partition(
    world: Any, tmp_path: Path
) -> None:
    pg, project, _serving, uids, stale = world
    await _write(project, tmp_path / 'm.jsonl')
    keys = _box_keys(pg, project)
    rows = list(repo.read_manifest_rows(tmp_path / 'm.jsonl'))
    assert len(rows) == PHOTOS * 2 // 3
    seen = set()
    for row in rows:
        (box,) = row['boxes']
        want = _expected(keys[row['item_key']], uids)
        assert box['cluster_uid'] == want, (row['item_key'], box)
        seen.add(want)
    # a placed box, an unassigned or unplaced box (None); never the older runs' cluster
    assert seen == {*map(str, uids), None}
    assert str(stale) not in seen


@pytest.mark.asyncio
async def test_a_project_with_no_served_run_has_no_cluster_on_any_box(
    unclustered: uuid.UUID, tmp_path: Path
) -> None:
    await _write(unclustered, tmp_path / 'm.jsonl')
    rows = list(repo.read_manifest_rows(tmp_path / 'm.jsonl'))
    assert rows
    assert {b['cluster_uid'] for r in rows for b in r['boxes']} == {None}


@pytest.fixture
def cluster_statements() -> Iterator[list[str]]:
    seen: list[str] = []

    def record(_conn: Any, _cur: Any, statement: str, *_rest: Any) -> None:
        if 'cluster_memberships' in statement:
            seen.append(statement)

    engine = current_async_engine().sync_engine
    event.listen(engine, 'before_cursor_execute', record)
    yield seen
    event.remove(engine, 'before_cursor_execute', record)


@pytest.mark.asyncio
async def test_the_clusters_are_read_once_per_chunk_of_items_never_per_box(
    world: Any, tmp_path: Path, cluster_statements: list[str]
) -> None:
    _pg, project, *_ = world
    written = await _write(project, tmp_path / 'm.jsonl')
    chunks = math.ceil(written / repo.MANIFEST_CHUNK)
    # a chunk of items reads the clusters of its boxes (the serving box partitions) once and the
    # clusters of the items themselves (the serving item partition, the background frames' strata)
    # once: two set reads a chunk, never one per box
    by_box = [s for s in cluster_statements if 'partition_id = ANY' in s]
    by_item = [s for s in cluster_statements if 'partition_id = ANY' not in s]
    assert len(by_box) == chunks
    assert len(by_item) == chunks
    assert len(cluster_statements) < written / 100


def test_the_box_cluster_read_walks_the_membership_key_without_a_scan(world: Any) -> None:
    pg, project, serving, *_ = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT box_key FROM box_state WHERE project_id = %s AND box_key IS NOT NULL '
                'ORDER BY box_key LIMIT %s',
                (project, repo.MANIFEST_CHUNK),
            )
        ]
        sql = str(reads._BOX_CLUSTERS).replace(':parts', '%(parts)s').replace(':keys', '%(keys)s')
        plan = '\n'.join(
            r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, {'parts': [serving], 'keys': keys})
        )
    # Two keyed plans serve this read, 11% apart in cost, and the visibility map picks between them:
    # the primary key (partition, subject) with a filter on the cluster (603 buffers), or, once the
    # table is vacuumed, an index-only skip scan of ``ix_cluster_memberships_cluster`` (32 buffers, no
    # heap fetch; measured at 0.6 ms each). Whether vacuum reached the table before the plan ran
    # flipped the winner, so the test holds what both share: no scan of the table, and the box keys
    # are in the index condition, not a filter.
    assert 'Seq Scan on cluster_memberships' not in plan, plan
    assert 'pk_cluster_memberships' in plan or 'ix_cluster_memberships_cluster' in plan, plan
    condition = next(line for line in plan.splitlines() if 'Index Cond' in line)
    assert 'subject_key = ANY' in condition, plan


ITEM_CLUSTERS = 3


@pytest.fixture(scope='module')
def item_world(world: Any) -> tuple[uuid.UUID, list[uuid.UUID], uuid.UUID]:
    """The ``world`` project with a served ITEM partition beside its box partition: three clusters,
    every fifth item unassigned and every thirteenth with no membership; older runs stay stored."""
    pg, project, *_ = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        uids = [make_identity(conn, project, 'item') for _ in range(ITEM_CLUSTERS)]
        stale = make_identity(conn, project, 'item')
        for _ in range(HISTORY):
            older = make_partition(conn, project)
            add_cluster(conn, older, stale)
            conn.execute(
                'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, '
                "cluster_uid, state, score) SELECT %s, %s, item_key, %s, 'assigned', 0.5 "
                'FROM item_state WHERE project_id = %s',
                (older, project, stale, project),
            )
            conn.execute(
                "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
                (older,),
            )
        serving = make_partition(conn, project)
        for number, uid in enumerate(uids, start=1):
            add_cluster(conn, serving, uid, number)
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
            'state, score) SELECT %s, %s, item_key, CASE WHEN item_key %% 5 = 0 THEN NULL '
            # by item_key / 3: the empty frames are every third item, so a plain modulus would put
            # them all in one cluster
            'ELSE (%s::uuid[])[(item_key / 3) %% %s + 1] END, '
            "CASE WHEN item_key %% 5 = 0 THEN 'unassigned' ELSE 'assigned' END, 0.5 "
            'FROM item_state WHERE project_id = %s AND item_key %% 13 <> 0',
            (serving, project, uids, ITEM_CLUSTERS, project),
        )
        conn.execute(
            "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
            (serving,),
        )
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
            "serving_partition_id, updated_by) VALUES (%s, 'item', 'class', %s, %s, 'test')",
            (project, primary_field(conn, project, 'item'), serving),
        )
        conn.execute('ANALYZE cluster_memberships')
    # the manifest reads each item's embedding state: a serving space has its vector table
    create_default_vector_tables(pg, project)
    return project, uids, stale


@pytest.mark.asyncio
async def test_background_frames_carry_their_item_cluster_from_the_serving_item_partition(
    item_world: Any, tmp_path: Path
) -> None:
    project, uids, stale = item_world
    async with async_session_factory()() as session, project_tx(session, project):
        await repo.write_region_manifest(
            session,
            project,
            tmp_path / 'm.jsonl',
            statuses=('detected', 'false_positive'),
            empty_statuses=('no_region_visible',),
            excluded_detector_ids=(),
            empty_bg_ratio=1.0,
            sample_seed=1,
        )
    rows = list(repo.read_manifest_rows(tmp_path / 'm.jsonl'))
    empties = [r for r in rows if r['region_status'] == 'no_region_visible']
    assert empties
    seen = set()
    for row in empties:
        key = row['item_key']
        want = None if key % 13 == 0 or key % 5 == 0 else str(uids[(key // 3) % ITEM_CLUSTERS])
        assert row['cluster_uid'] == want, row
        seen.add(want)
    assert seen == {*map(str, uids), None}
    assert str(stale) not in seen
    assert all('cluster_uid' not in r for r in rows if r['region_status'] != 'no_region_visible')


def test_the_item_cluster_read_walks_the_membership_key_without_a_scan(
    world: Any, item_world: Any
) -> None:
    pg, project, *_ = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key LIMIT %s',
                (project, repo.MANIFEST_CHUNK),
            )
        ]
        sql = (
            str(reads._ITEM_CLUSTERS).replace(':flt_project', '%(p)s').replace(':keys', '%(keys)s')
        )
        plan = '\n'.join(
            r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, {'p': project, 'keys': keys})
        )
    assert 'Seq Scan on cluster_memberships' not in plan, plan
    assert 'pk_cluster_memberships' in plan, plan

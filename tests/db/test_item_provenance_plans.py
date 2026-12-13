"""Plans of the item wire's provenance reads (pending the wave run: needs PostgreSQL 18).

A page of 50 items reads its analysers by primary key, the claims that decided its classes by
primary key, the newest flag and audit claims and the claims by which an import drew an item by the
photo index, the times of its imports by primary key and its serving placements by the membership
key. At the size a library holds, none holds a sequential scan of a large table.
Following ``test_state_plans.py``: a project of our own at library size (``_plan_seed``) beside a
neighbour, no planner option set.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import NEIGHBOUR_PHOTOS, claims, detections_and_results, library, neighbour
from _research_seed import make_partition, make_project, primary_field
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.repos import item_provenance as reads


pytestmark = pytest.mark.db

PAGE = 50
ANALYSERS = 5_000
IMPORTS = 5_000
CLUSTERS = 20_000
"""Clusters of the served partition: a library of 100,000 items groups into thousands, and a page
reads the cluster number of 50 of them by key, never by hashing the whole partition."""
EARLIER = 4
"""Refreshes before the served partition: each kept, each holding the clusters it carried over."""
LARGE = ('claims', 'items', 'item_state', 'cluster_memberships', 'photos')


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'prov-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    detections_and_results(conn, project)
    claims(conn, project)
    # a flag on one item in ten, an audit draw on one in twenty-five
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_crop_id, subject_bbox, subject_frame, payload) SELECT project_id, 'human', "
        "'api', CASE WHEN item_key %% 10 = 0 THEN 'needs_new_class' ELSE 'audit_sampled' END, "
        "'item', photo_key, crop_id, '{0.1,0.1,0.5,0.5}'::real[], 1, "
        '\'{"note": "n", "batch_id": "b", "label_name": "car", '
        '"label_source": "vlm"}\' FROM items WHERE project_id = %s '
        'AND (item_key %% 10 = 0 OR item_key %% 25 = 0)',
        (project,),
    )
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) SELECT '
        "'score', 'scorer' || n, 'v1', md5(n::text) FROM generate_series(1, %s) n",
        (ANALYSERS,),
    )
    _serve(conn, project)
    neighbour(conn, results=True, photos=NEIGHBOUR_PHOTOS)
    conn.execute('VACUUM (ANALYZE)')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'detections',
        'item_region_results',
        'claims',
        'analysers',
    ),
)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project'])


def _serve(conn: Any, project: uuid.UUID) -> None:
    """Every item of the project placed in one of ``CLUSTERS`` clusters of a served partition. The identities
    were carried over from ``EARLIER`` refreshes (partitions are kept), so a cluster id alone names a row of
    each partition and only the partition and the cluster together name one."""
    conn.execute(
        'INSERT INTO cluster_identities (project_id, target, level) '
        "SELECT %s, 'item', 'class' FROM generate_series(1, %s)",
        (project, CLUSTERS),
    )
    for _ in range(EARLIER):
        _clusters_of(conn, project, make_partition(conn, project, status='ready'))
    partition = make_partition(conn, project)
    _clusters_of(conn, project, partition)
    conn.execute(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
        "state, score, margin) SELECT %s, %s, i.item_key, c.cluster_uid, 'assigned', 0.5, 0.1 "
        'FROM items i JOIN (SELECT cluster_uid, row_number() OVER () AS n FROM partition_clusters '
        'WHERE partition_id = %s) c ON c.n = i.item_key %% %s + 1 WHERE i.project_id = %s',
        (partition, project, partition, CLUSTERS, project),
    )
    conn.execute("UPDATE cluster_partitions SET status = 'ready' WHERE id = %s", (partition,))
    conn.execute(
        'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
        "serving_partition_id, updated_by) VALUES (%s, 'item', 'class', %s, %s, 'test')",
        (project, primary_field(conn, project), partition),
    )


def _clusters_of(conn: Any, project: uuid.UUID, partition: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO partition_clusters (partition_id, cluster_uid, project_id, display_no, '
        "transition, size) SELECT %s, cluster_uid, %s, row_number() OVER (), 'new', 1 "
        "FROM cluster_identities WHERE project_id = %s AND target = 'item'",
        (partition, project, project),
    )


class _Recorder:
    """Stands in for the session: keeps the statement a read sends."""

    def __init__(self) -> None:
        self.statements: list[tuple[Any, Any]] = []

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self.statements.append((statement, params))
        return []


def _plan(conn: Any, recorder: _Recorder) -> str:
    [(statement, params)] = recorder.statements
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    plan = app_explain(conn, 'EXPLAIN ' + str(compiled), {**compiled.params, **(params or {})})
    return '\n'.join(r[0] for r in plan.fetchall())


def _assert_indexed(plan: str, index: str) -> None:
    assert index in plan, plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


def _page(conn: Any, project: uuid.UUID) -> list[tuple[int, int, uuid.UUID]]:
    """A page of items from the middle of the library, ``(item_key, photo_key, crop_id)``."""
    return [
        tuple(r)
        for r in conn.execute(
            'SELECT item_key, photo_key, crop_id FROM items WHERE project_id = %s '
            'ORDER BY item_key OFFSET 50000 LIMIT %s',
            (project, PAGE),
        ).fetchall()
    ]


def test_the_pages_analysers_are_read_by_primary_key(planner) -> None:
    conn, _ = planner
    ids = [r[0] for r in conn.execute('SELECT analyser_id FROM analysers LIMIT 60').fetchall()]
    recorder = _Recorder()
    asyncio.run(reads.read_analysers(recorder, ids))  # type: ignore[arg-type]
    plan = _plan(conn, recorder)
    assert 'pk_analysers' in plan, plan
    assert 'Seq Scan on analysers' not in plan, plan


def test_the_class_claims_of_a_page_are_read_by_primary_key(planner) -> None:
    conn, project = planner
    ids = [
        r[0]
        for r in conn.execute(
            "SELECT claim_id FROM claims WHERE project_id = %s AND kind = 'class_set' "
            'ORDER BY claim_id OFFSET 50000 LIMIT %s',
            (project, PAGE),
        ).fetchall()
    ]
    recorder = _Recorder()
    asyncio.run(reads.read_class_claims(recorder, ids))  # type: ignore[arg-type]
    _assert_indexed(_plan(conn, recorder), 'pk_claims')


def test_the_newest_flags_and_draws_of_a_page_are_read_by_the_photo_index(planner) -> None:
    conn, project = planner
    page = _page(conn, project)
    recorder = _Recorder()
    asyncio.run(
        reads.read_newest_draws(
            recorder,  # type: ignore[arg-type]
            [p for _, p, _ in page],
            [c for _, _, c in page],
        )
    )
    plan = _plan(conn, recorder)
    _assert_indexed(plan, 'ix_claims_photo')


def test_the_placements_of_a_page_are_read_by_the_membership_key(planner) -> None:
    conn, project = planner
    page = _page(conn, project)
    recorder = _Recorder()
    unmoved = SimpleNamespace(moved_partition_id=None, moved_cluster_uid=None)
    records = [SimpleNamespace(item_key=k, state=unmoved) for k, _, _ in page]
    asyncio.run(reads.read_placements(recorder, project, records))  # type: ignore[arg-type]
    plan = _plan(conn, recorder)
    _assert_indexed(plan, 'pk_cluster_memberships')
    assert 'pk_partition_clusters' in plan, plan
    assert 'Seq Scan on partition_clusters' not in plan, plan


def test_the_import_claims_of_a_page_are_read_by_the_photo_index(planner) -> None:
    conn, project = planner
    page = _page(conn, project)
    recorder = _Recorder()
    asyncio.run(
        reads.read_standalone_items(
            recorder,  # type: ignore[arg-type]
            [p for _, p, _ in page],
            [c for _, _, c in page],
        )
    )
    _assert_indexed(_plan(conn, recorder), 'ix_claims_photo')


def test_the_import_times_of_a_page_are_read_by_primary_key(planner) -> None:
    conn, project = planner
    conn.execute(
        'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
        "SELECT %s, 'src' || n, 'coco', '{}', '{}' FROM generate_series(1, %s) n",
        (project, IMPORTS),
    )
    conn.execute('ANALYZE dataset_imports')
    ids = [r[0] for r in conn.execute('SELECT id FROM dataset_imports LIMIT 5').fetchall()]
    recorder = _Recorder()
    asyncio.run(reads.read_import_times(recorder, ids))  # type: ignore[arg-type]
    plan = _plan(conn, recorder)
    assert 'pk_dataset_imports' in plan, plan

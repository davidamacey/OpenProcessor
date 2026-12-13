"""The VectorChord index of a space: the extension, the build and swap, the plan as the application role, recall.

* The server runs the image's VectorChord (the version pinned in docker/postgres/Dockerfile), preloaded.
* :func:`src.services.vector_index.build.build_index` builds the ``vchordrq`` index concurrently under the
  staging name and renames it into place; a rebuild with other lists replaces it and leaves one index.
* As ``op_app`` under row security (``_app_plan.as_app``), the plain and the prefiltered statement of
  :mod:`src.db.repos.vector_search` with the probes set for the transaction are an ``Index Scan using rq_*``
  ordered by the distance; the prefiltered one carries the filter as a subplan on that scan (the shape
  vchordrq's prefilter evaluates inside the scan), and the knn statement of the near-duplicate reads uses it.
* A space filled past the size an exact search serves with no index is found by the embedding-backfill tick
  (``index_work``, one catalogue read as ``op_app``) and the run it starts (``RecordReindexIndex.finish``, the body of
  the ``relist`` job) leaves a valid index sized for its rows, after which the tick finds nothing to do.
* Recall@10 of the index at the product's probes against the exact answer is at least 0.95, plain and with a
  narrow prefiltered filter. The vectors are a seeded mixture of 64 Gaussian clusters on the unit sphere: this
  guards the mechanics (lists, probes, rerank, prefilter); the recall claim on real vectors is the 1M bench
  (scripts/bench/vectordb/vchord_product.py), not this test.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import psycopg
import pytest
from _app_plan import as_app, check_no_jit
from _vector_world import (
    WORLD_TABLES,
    late_world_seed,
    new_project,
    recipe_env,
    search_world_seed,
    world_from_handle,
)
from fixtures.seed_cache import Seed, seed_handle

from src.config.database import VECTOR_USER
from src.db.engine import new_vector_async_engine
from src.db.queries.vector_index import index_options, index_state_query
from src.db.repos import reindex_reads, vector_index_build, vector_search
from src.db.session import async_session_factory, project_tx
from src.db.vector_names import index_name
from src.domain import vector_index
from src.domain.embedding_spaces import Target, VectorIndexSpec
from src.services.embedding_spaces.reindex_vectors import RecordReindexIndex
from src.services.periodic.embedding_backfill import index_work
from src.services.vector_index import paths
from src.services.vector_index.build import build_index


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

DOCKERFILE = Path(__file__).resolve().parents[2] / 'docker' / 'postgres' / 'Dockerfile'
LIMIT = 50


def test_the_server_runs_the_pinned_vectorchord_preloaded(pg: PgDatabase) -> None:
    pinned = re.search(r'^ARG VCHORD_VERSION=(\S+)$', DOCKERFILE.read_text(), re.M)
    assert pinned
    with psycopg.connect(pg.conninfo('super')) as conn:
        versions: dict[str, str] = dict(
            conn.execute(
                "SELECT extname, extversion FROM pg_extension WHERE extname IN ('vchord', 'vector')"
            ).fetchall()
        )
        preload = conn.execute('SHOW shared_preload_libraries').fetchone()
    assert versions['vchord'] == pinned.group(1)
    assert versions['vector'] == '0.8.7'
    assert preload is not None
    assert 'vchord' in preload[0].split(',')


def _indexes(pg: PgDatabase, table: str) -> dict[str, str]:
    with psycopg.connect(pg.conninfo('super')) as conn:
        rows = conn.execute(
            'SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s',
            tuple(table.split('.', 1)),
        ).fetchall()
    return {name: definition for name, definition in rows if not name.endswith('_pkey')}


def test_a_build_swaps_the_index_in_under_the_live_name_and_a_rebuild_replaces_it(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.box_space.vector_table
    asyncio.run(build_index(table, VectorIndexSpec(lists=4, build_threads=2)))
    first = _indexes(pg, table)
    assert list(first) == [index_name(table)]
    assert 'USING vchordrq (embedding halfvec_cosine_ops)' in first[index_name(table)]
    assert 'lists = [4]' in first[index_name(table)]
    asyncio.run(build_index(table, VectorIndexSpec(lists=8, build_threads=2)))
    second = _indexes(pg, table)
    assert list(second) == [index_name(table)]
    assert 'lists = [8]' in second[index_name(table)]


async def _state(conn: Any, table: str, *, staging: bool = False) -> tuple[bool, bool]:
    row = await vector_index_build.index_state(conn, table, staging=staging)
    assert row is not None
    return (row.indisvalid, row.indisready)


def test_the_repository_steps_build_check_swap_and_clear_an_index(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.box_space.vector_table
    scratch = (
        '_'.join(table.split('_')[:2]) + '_cpt_scratch'
    )  # a table of the same form, truncated alone

    async def steps() -> list[tuple[bool, bool]]:
        engine = new_vector_async_engine('op-vector-index-test')
        seen: list[tuple[bool, bool]] = []
        try:
            async with engine.execution_options(isolation_level='AUTOCOMMIT').connect() as conn:
                await vector_index_build.drop_index(conn, table, staging=True)
                await vector_index_build.create_index(
                    conn, table, VectorIndexSpec(lists=4, build_threads=2)
                )
                seen.append(await _state(conn, table, staging=True))
                await vector_index_build.drop_index(conn, table)
                await vector_index_build.rename_staging(conn, table)
                seen.append(await _state(conn, table))
                await vector_index_build.run_drop_table(conn, 'SELECT 1')
                await vector_index_build.truncate_table(conn, scratch)
        finally:
            await engine.dispose()
        return seen

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE {scratch} (LIKE {table})')
        # the vector tables are the vector role's own (it makes them and may truncate them): so is this one
        conn.execute(f'ALTER TABLE {scratch} OWNER TO {VECTOR_USER}')
        try:
            assert asyncio.run(steps()) == [(True, True), (True, True)]
        finally:
            conn.execute(f'DROP TABLE {scratch}')
    assert index_state_query(table).startswith('SELECT')


def test_the_tick_finds_a_filled_space_with_no_index_and_its_relist_run_builds_one(
    pg: PgDatabase, late_world: World
) -> None:
    space = late_world.item_space
    table = space.vector_table

    async def work() -> tuple[reindex_reads.TableIndexState, list[str]]:
        async with async_session_factory()() as session:
            async with project_tx(session, late_world.project):
                states = await reindex_reads.index_states(session, [table])
            found = await index_work(session, late_world.project, [space], time.time())
        return states[table], [f.vector_table for f in found]

    before, found = asyncio.run(work())
    assert before.rows > vector_index.INDEX_MIN_ROWS
    assert not before.has_index
    assert found == [table]

    asyncio.run(RecordReindexIndex().finish(space))

    after, found = asyncio.run(work())
    assert after.has_index
    assert after.valid
    assert found == []
    assert list(_indexes(pg, table)) == [index_name(table)]


@pytest.fixture(scope='module')
def item_index(search_world: World) -> str:
    """The item space's table with a vchordrq index of 16 lists (built by the seed, once for the plan tests)."""
    return search_world.item_space.vector_table


def _app_plan(
    pg: PgDatabase, project: Any, settings: paths.ScanSettings, sql: str, params: dict[str, Any]
) -> str:
    with (
        psycopg.connect(pg.conninfo('super'), autocommit=True) as conn,
        as_app(conn, project) as app,
    ):
        app.execute(
            vector_search.SCAN_SETTINGS_SQL.replace(':probes', '%(probes)s')
            .replace(':epsilon', '%(epsilon)s')
            .replace(':prefilter', '%(prefilter)s'),
            vector_search.scan_values(settings),
        )
        probes = app.execute("SELECT current_setting('vchordrq.probes')").fetchone()
        rows = app.execute('EXPLAIN ' + re.sub(r':(\w+)', r'%(\1)s', sql), params).fetchall()
    check_no_jit(rows, sql)
    assert probes is not None
    assert probes[0] == str(settings.probes)
    return '\n'.join(r[0] for r in rows)


def _params(world: World) -> dict[str, Any]:
    return {
        'search_project': world.project,
        'flt_project': world.project,
        'search_vector': '[' + ','.join(['0.5'] * world.dim) + ']',
        'search_limit': LIMIT,
    }


def test_the_plain_search_is_an_index_scan_of_the_vchordrq_index_with_the_probes_set(
    pg: PgDatabase, search_world: World, item_index: str
) -> None:
    settings = paths.scan_settings(paths.SearchPath.PLAIN, LIMIT, kept=10**6, lists=16)
    sql = vector_search.indexed_sql(
        Target.ITEM, item_index, 's.class_id = 1', None, prefilter=False
    )
    plan = _app_plan(pg, search_world.project, settings, sql, _params(search_world))
    assert f'Index Scan using {index_name(item_index)}' in plan, plan
    assert 'Order By: (embedding <=>' in plan.replace('v.embedding', 'embedding'), plan
    assert 'Sort' not in plan.split('Index Scan')[0], plan


def test_the_prefiltered_search_carries_the_filter_as_a_subplan_on_the_index_scan(
    pg: PgDatabase, search_world: World, item_index: str
) -> None:
    settings = paths.scan_settings(paths.SearchPath.PREFILTER, LIMIT, kept=20_000, lists=16)
    assert settings.prefilter
    sql = vector_search.indexed_sql(Target.ITEM, item_index, 's.class_id = 1', None, prefilter=True)
    plan = _app_plan(pg, search_world.project, settings, sql, _params(search_world))
    scan = plan.split(f'Index Scan using {index_name(item_index)}', 1)
    assert len(scan) == 2, plan
    assert re.search(r'Filter: .*SubPlan', scan[1]), plan
    # the subplan probes the filter's table by key, one row: VectorChord's prefilter is for a filter that is
    # strict and cheap (https://docs.vectorchord.ai/vectorchord/usage/prefilter.html); ``pk_item_state`` or
    # ``ix_item_state_project_key`` (project and key, revision 0055) are the same one-row probe
    assert re.search(
        r'Index (Only )?Scan using (pk_item_state|ix_item_state_project_key)', scan[1]
    ), plan
    assert 'item_key = v.subject_key' in scan[1], plan


def test_the_near_duplicate_knn_uses_the_vchordrq_index(
    pg: PgDatabase, search_world: World, item_index: str
) -> None:
    settings = paths.scan_settings(paths.SearchPath.PLAIN, 10, kept=10**6, lists=16)
    sql = vector_search.knn_frame_sql(item_index)
    params = {
        'knn_project': search_world.project,
        'knn_keys': [1, 2, 3],
        'knn_scope': None,
        'knn_k': 10,
    }
    plan = _app_plan(pg, search_world.project, settings, sql, params)
    assert f'Index Scan using {index_name(item_index)}' in plan, plan


def test_a_prefiltered_search_under_another_projects_scope_reads_nothing(
    search_world: World, item_index: str
) -> None:
    """Row security holds with the filter evaluated inside the vchordrq scan: the policy quals are stable
    init plans, so the prefilter keeps them, and the executor checks the rows again."""
    other = new_project()
    settings = vector_search.ScanSettings(16, paths.EPSILON, prefilter=True)

    async def run(scope: uuid.UUID) -> list[Any]:
        async with async_session_factory()() as session, project_tx(session, scope):
            await vector_search.apply_scan_settings(session, settings)
            return await vector_search.search_indexed(
                session,
                search_world.project,
                target=Target.ITEM,
                table=item_index,
                vector='[' + ','.join(['0.5'] * search_world.dim) + ']',
                where='',
                params={},
                excluded_key=None,
                limit=10,
                prefilter=True,
            )

    assert asyncio.run(run(other)) == []
    assert len(asyncio.run(run(search_world.project))) == 10


# --- recall --------------------------------------------------------------------------------------------

DIM = 256
CLUSTERS = 64
ROWS = 32_000
QUERIES = 40
K = 10
RECALL_BAR = 0.95


def _mixture(rng: np.random.Generator, n: int) -> np.ndarray:
    centres = rng.normal(size=(CLUSTERS, DIM)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    which = rng.integers(0, CLUSTERS, size=n)
    points = centres[which] + 0.35 * rng.normal(size=(n, DIM)).astype(np.float32) / np.sqrt(DIM)
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def _text(v: np.ndarray) -> str:
    return '[' + ','.join(f'{x:.5f}' for x in v) + ']'


def _recall_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261205)
    data = _mixture(rng, ROWS + QUERIES)
    return data[:ROWS], data[ROWS:]


def _recall_seed(conn: psycopg.Connection[Any]) -> None:
    """A plain table of seeded vectors with a vchordrq index of 64 lists, built with the product's
    options."""
    table, _ = _recall_data()
    spec = VectorIndexSpec(lists=CLUSTERS, build_threads=2)
    conn.execute('DROP TABLE IF EXISTS recall_vectors')
    conn.execute(
        f'CREATE TABLE recall_vectors (k bigint PRIMARY KEY, grp int NOT NULL, '
        f'embedding halfvec({DIM}) NOT NULL)'
    )
    with conn.cursor().copy('COPY recall_vectors (k, grp, embedding) FROM STDIN') as copy:
        for i, v in enumerate(table):
            copy.write_row((i, i % 32, _text(v)))
    conn.execute(
        'CREATE INDEX recall_rq ON recall_vectors USING vchordrq (embedding halfvec_cosine_ops) '
        f'WITH (options = $${index_options(spec)}\n$$)'
    )
    conn.execute('ANALYZE recall_vectors')


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """Both worlds, the item index of the search world, and the recall table."""
    search = search_world_seed(conn)
    late = late_world_seed(conn)
    with recipe_env(conn):
        asyncio.run(
            build_index(
                world_from_handle(search).item_space.vector_table,
                VectorIndexSpec(lists=16, build_threads=2),
            )
        )
    _recall_seed(conn)
    return {'search': search, 'late': late}


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


@pytest.fixture(scope='module')
def search_world(pg: PgDatabase) -> World:
    return world_from_handle(seed_handle(pg, PG_SEED)['search'])


@pytest.fixture(scope='module')
def late_world(pg: PgDatabase) -> World:
    return world_from_handle(seed_handle(pg, PG_SEED)['late'])


@pytest.fixture(scope='module')
def recall_table(pg: PgDatabase) -> tuple[str, np.ndarray, np.ndarray]:
    """The seeded vectors of the recall table, and the queries (held out of the table)."""
    seed_handle(pg, PG_SEED)
    table, queries = _recall_data()
    return 'recall_vectors', table, queries


def _recall(pg: PgDatabase, queries: np.ndarray, settings: paths.ScanSettings, where: str) -> float:
    hits = 0
    with psycopg.connect(pg.conninfo('super')) as conn:
        conn.execute(
            vector_search.SCAN_SETTINGS_SQL.replace(':probes', '%(probes)s')
            .replace(':epsilon', '%(epsilon)s')
            .replace(':prefilter', '%(prefilter)s'),
            vector_search.scan_values(settings),
        )
        for q in queries:
            literal = _text(q)
            approx = conn.execute(
                f'SELECT k FROM recall_vectors WHERE {where} '
                'ORDER BY embedding <=> CAST(%s AS halfvec) LIMIT %s',
                (literal, K),
            ).fetchall()
            conn.execute('SET LOCAL enable_indexscan = off')
            exact = conn.execute(
                f'SELECT k FROM recall_vectors WHERE {where} '
                'ORDER BY embedding <=> CAST(%s AS halfvec) LIMIT %s',
                (literal, K),
            ).fetchall()
            conn.execute('SET LOCAL enable_indexscan = on')
            hits += len({r[0] for r in approx} & {r[0] for r in exact})
    return hits / (K * len(queries))


def test_recall_at_10_at_the_products_probes_meets_the_bar(
    pg: PgDatabase, recall_table: tuple[str, np.ndarray, np.ndarray]
) -> None:
    _, _, queries = recall_table
    settings = paths.scan_settings(paths.SearchPath.PLAIN, K, kept=ROWS, lists=CLUSTERS)
    assert settings.probes == vector_index.probes(CLUSTERS, vector_index.DEFAULT_PROBES_PERCENT)
    assert _recall(pg, queries, settings, 'true') >= RECALL_BAR


def test_recall_at_10_of_a_narrow_prefiltered_search_meets_the_bar(
    pg: PgDatabase, recall_table: tuple[str, np.ndarray, np.ndarray]
) -> None:
    """One group of 32 (about 3 %): the probes rise until the expected survivors cover the depth."""
    _, _, queries = recall_table
    kept = ROWS // 32
    settings = paths.scan_settings(paths.SearchPath.PREFILTER, K, kept=kept, lists=CLUSTERS)
    assert settings.prefilter
    assert _recall(pg, queries, settings, 'grp = 7') >= RECALL_BAR

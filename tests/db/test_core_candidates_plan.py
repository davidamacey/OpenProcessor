"""The batched near-duplicate candidate read of a core ``/ingest`` request: one lateral statement
for all the new photos, served by the vector table's primary key and HNSW index, never a scan.

The world has no frame space: the frame statement runs over the item vector table, which has the
same shape (``subject_key`` plus ``embedding``), as the sibling plan tests of the item neighbours do.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _site_plan import run_pg
from _vector_world import WORLD_TABLES, _no_scan_of, search_world_seed
from fixtures.seed_cache import Seed

from src.db.repos.vector_search import KNN_KEY_CHUNK, knn_by_keys
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


NEW_PHOTOS = 64


def test_the_candidates_of_a_request_are_one_statement_that_never_scans_the_vector_table(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.item_space.vector_table
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # a space's table carries its HNSW index (src/db/vector_ddl.py); the world's table has none
        conn.execute(
            f'CREATE INDEX IF NOT EXISTS ix_core_candidates_hnsw ON {table} '
            'USING hnsw (embedding halfvec_cosine_ops)'
        )
        conn.execute(f'ANALYZE {table}')
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key LIMIT %s',
                (search_world.project, NEW_PHOTOS),
            ).fetchall()
        ]
    assert 1 < len(keys) <= KNN_KEY_CHUNK

    neighbours, plans = run_pg(
        pg,
        lambda s: knn_by_keys(
            s, search_world.project, table=table, keys=keys, k=10, target=Target.FRAME
        ),
    )
    assert neighbours
    assert len(plans) == 1, f'{len(plans)} statements for {len(keys)} photos'
    _no_scan_of(plans, table)

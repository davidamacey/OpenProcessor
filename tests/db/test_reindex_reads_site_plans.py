"""Plans of the re-index job's reads as the application role (needs PostgreSQL 18).

Each function runs on a real session in ``project_tx`` over the search world (items, boxes and their vectors
beside another project's), and every statement the driver got is explained as the application role: the page of
subjects walks the key, the sample is a page sample, the stored-vector read and the item lookup probe by key, the
catalogue read touches no table of the record.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _site_plan import assert_plan, connect, reads_by_index, run_real
from _vector_world import WORLD_TABLES, World, search_world_seed
from fixtures.seed_cache import Seed

from src.db.repos import reindex_reads
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    import psycopg

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)
PAGE = 50


@pytest.fixture
def conn(pg, search_world):
    with connect(pg) as c:
        # the world's keys are bare names; the reads turn a stored key into a store key (a known root first)
        c.execute(
            "UPDATE photos SET storage_key = 'source/' || photo_key || '.jpg' "
            "WHERE project_id = %s AND storage_key NOT LIKE 'source/%%'",
            (search_world.project,),
        )
        yield c


def _keys(conn: Any, world: World, table: str, column: str, n: int = 40) -> list[int]:
    return [
        r[0]
        for r in conn.execute(
            f'SELECT {column} FROM {table} WHERE project_id = %s ORDER BY {column} OFFSET 5000 LIMIT %s',
            (world.project, n),
        )
    ]


@pytest.mark.parametrize(
    ('target', 'subject'),
    [(Target.ITEM, 'item_state'), (Target.BOX, 'box_state')],
)
def test_a_page_of_subjects_walks_the_key_and_probes_the_vectors(
    conn, search_world, target, subject
) -> None:
    space = search_world.item_space if target is Target.ITEM else search_world.box_space
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: reindex_reads.page_docs(
            s,
            search_world.project,
            target,
            space.vector_table,
            after=0,
            limit=PAGE,
            missing_only=True,
        ),
    )
    assert len(found) == PAGE
    assert_plan(
        plans[0],
        never_scanned=(
            subject,
            'photos',
            space.vector_table.split('.', 1)[1],
        ),
    )


def test_the_subjects_among_keys_are_read_by_key(conn, search_world) -> None:
    keys = _keys(conn, search_world, 'item_state', 'item_key')
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: reindex_reads.docs_by_keys(s, search_world.project, Target.ITEM, keys),
    )
    assert len(found) == len(keys)
    reads_by_index(plans[0], 'item_state')


def test_the_subject_totals_read_the_summaries(conn, search_world) -> None:
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: reindex_reads.count_subjects(s, search_world.project, Target.ITEM),
    )
    assert found > 0
    assert_plan(
        plans[0],
        never_scanned=(
            'item_state',
            'items',
        ),
    )


def test_the_stored_count_reads_the_vector_table_by_its_key(conn, search_world) -> None:
    table = search_world.item_space.vector_table
    found, plans = run_real(
        conn, search_world.project, lambda s: reindex_reads.count_stored(s, table)
    )
    assert found > 0
    # every row of the table is the answer: one aggregate over one scan of the vector table, no join
    assert plans[0].count(' on ') == 1, plans[0]
    assert table.split('.', 1)[1] in plans[0], plans[0]


def test_the_index_states_are_one_catalogue_read(conn, search_world) -> None:
    table = search_world.item_space.vector_table
    found, plans = run_real(
        conn, search_world.project, lambda s: reindex_reads.index_states(s, [table])
    )
    assert table in found
    assert 'pg_index' in reindex_reads.INDEX_STATES_SQL
    assert_plan(
        plans[0],
        never_scanned=(
            'item_state',
            'items',
            'photos',
        ),
    )


def test_the_sample_is_a_page_sample_of_the_vector_table(conn, search_world) -> None:
    table = search_world.item_space.vector_table
    found, plans = run_real(
        conn, search_world.project, lambda s: reindex_reads.sample_keys(s, table, 20, percent=1.0)
    )
    assert 0 < len(found) <= 20
    assert 'Sample Scan' in plans[0], plans[0]


def test_the_stored_texts_are_read_by_the_primary_key(conn, search_world) -> None:
    table = search_world.item_space.vector_table
    keys = _keys(conn, search_world, table, 'subject_key', 10)
    found, plans = run_real(
        conn, search_world.project, lambda s: reindex_reads.stored_texts(s, table, keys)
    )
    assert set(found) == set(keys)
    assert_plan(plans[0], never_scanned=(table.split('.', 1)[1],))


def test_the_items_of_boxes_are_read_by_the_box_key(conn, search_world) -> None:
    boxes = _keys(conn, search_world, 'box_state', 'box_key', 40)
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: reindex_reads.item_keys_of_boxes(s, search_world.project, boxes),
    )
    assert found
    assert_plan(plans[0], never_scanned=('box_state',))

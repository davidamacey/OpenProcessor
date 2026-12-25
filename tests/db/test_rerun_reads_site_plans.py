"""Plans of the re-run reads as the application role (needs PostgreSQL 18).

Each function runs on a real session in ``project_tx`` over the search world (100,000 items, boxes and vectors
beside another project's, plus detections, region results and an analysis ledger written here) and every
statement the driver got is explained as the application role. Reads by key, by image id and the keyset pages
read through an index and hold no sequential scan of ``photos``, ``item_state``, ``box_state`` or the ledger.
The cohort counts and the breakdown aggregate the whole project by definition: they are run and their plan read
only for the table they must not read in full without the project key.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _plan_seed import detections_and_results, ledger
from _site_plan import assert_plan, connect, run_real
from _vector_world import SEARCH_WORLD_SEED, World
from fixtures.seed_cache import Seed

from src.db.queries.item_filter import FilterSql
from src.db.repos import rerun_reads as rr
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import psycopg

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _extras(conn: psycopg.Connection[Any], handle: dict[str, Any]) -> dict[str, Any]:
    project = uuid.UUID(handle['project'])
    det = detections_and_results(conn, project)
    ledger(conn, project, det, 'faces')
    for table in ('detections', 'item_region_results', 'analysis_ledger'):
        conn.execute(f'ANALYZE {table}')
    return handle


PG_SEED = Seed(
    _extras,
    on=SEARCH_WORLD_SEED,
    defer_foreign_keys=('detections', 'item_region_results', 'analysis_ledger'),
)

WHERE = FilterSql('NOT s.holdout', {})
BIG = ('photos', 'item_state', 'box_state', 'analysis_ledger', 'items')


@pytest.fixture
def conn(pg):
    with connect(pg) as c:
        yield c


def _rows(conn: Any, world: World, sql: str, *params: Any) -> list[Any]:
    return [r[0] for r in conn.execute(sql, (world.project, *params))]


def test_photos_by_image_ids_read_the_image_id_index(conn, search_world) -> None:
    ids = [
        to_wire(i)
        for i in _rows(
            conn, search_world, 'SELECT image_id FROM photos WHERE project_id = %s LIMIT 20'
        )
    ]
    found, plans = run_real(
        conn, search_world.project, lambda s: rr.photos_by_image_ids(s, search_world.project, ids)
    )
    assert set(found) == set(ids)
    assert_plan(plans[0], never_scanned=(*BIG,))


def test_photos_of_items_read_the_item_and_photo_keys(conn, search_world) -> None:
    keys = _rows(conn, search_world, 'SELECT item_key FROM items WHERE project_id = %s LIMIT 30')
    found, plans = run_real(conn, search_world.project, lambda s: rr.photos_of_items(s, keys))
    assert found
    assert_plan(plans[0], never_scanned=(*BIG,))


def test_a_page_of_photos_walks_the_project_photo_index(conn, search_world) -> None:
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: rr.photos_page(s, search_world.project, after=50_000, limit=50),
    )
    assert len(found) == 50
    assert_plan(plans[0], never_scanned=(*BIG,))


def test_a_page_by_ledger_state_reads_the_open_ledger(conn, search_world) -> None:
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: rr.photos_in_ledger_states(
            s, search_world.project, 'faces', ['failed'], after=0, limit=50, except_reason='gate'
        ),
    )
    assert len(found) == 50
    assert_plan(plans[0], never_scanned=(*BIG,))


def test_the_photos_not_run_anti_join_the_ledger_by_key(conn, search_world) -> None:
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: rr.photos_not_run(s, search_world.project, 'other', after=0, limit=50),
    )
    assert len(found) == 50
    assert_plan(
        plans[0],
        never_scanned=(
            'photos',
            'analysis_ledger',
        ),
    )


def test_the_stage_off_page_reads_the_open_ledger(conn, search_world) -> None:
    _, plans = run_real(
        conn,
        search_world.project,
        lambda s: rr.photos_stage_off(s, search_world.project, 'faces', after=0, limit=50),
    )
    assert_plan(plans[0], never_scanned=(*BIG,))


def test_the_photos_of_a_filter_page_by_the_photo_rank_index(conn, search_world) -> None:
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: rr.photos_of_where(s, search_world.project, WHERE, after=1000, limit=50),
    )
    assert len(found) == 50
    assert_plan(
        plans[0],
        never_scanned=(
            'photos',
            'item_state',
        ),
    )


def test_the_cohort_keys_page_by_the_item_key(conn, search_world) -> None:
    found, plans = run_real(
        conn,
        search_world.project,
        lambda s: rr.cohort_keys_page(s, search_world.project, WHERE, after=50_000, limit=50),
    )
    assert len(found) == 50
    assert_plan(plans[0], never_scanned=('item_state',))


def test_the_cohort_counts_and_breakdown_read_the_project(conn, search_world) -> None:
    (total, no_box), plans = run_real(
        conn, search_world.project, lambda s: rr.count_cohort(s, search_world.project, WHERE)
    )
    assert total > 0
    assert no_box >= 0
    assert 'item_state' in plans[0], plans[0]
    found, plans = run_real(
        conn, search_world.project, lambda s: rr.cohort_breakdown(s, search_world.project, WHERE)
    )
    assert found
    assert 'box_state' in plans[0], plans[0]


def test_the_region_state_of_items_reads_the_primary_key(conn, search_world) -> None:
    keys = _rows(conn, search_world, 'SELECT item_key FROM items WHERE project_id = %s LIMIT 30')
    found, plans = run_real(conn, search_world.project, lambda s: rr.region_state_of_items(s, keys))
    assert set(found) == set(keys)
    assert_plan(plans[0], never_scanned=('item_state',))


def test_the_items_of_photos_and_their_boxes_are_two_keyed_reads(conn, search_world) -> None:
    photos = _rows(conn, search_world, 'SELECT photo_key FROM items WHERE project_id = %s LIMIT 20')
    found, plans = run_real(conn, search_world.project, lambda s: rr.items_with_boxes(s, photos))
    assert found
    assert len(plans) == 2
    for plan in plans:
        assert_plan(
            plan,
            never_scanned=(
                'item_state',
                'box_state',
            ),
        )


def test_the_vectors_of_keys_and_boxes_read_the_vector_primary_key(conn, search_world) -> None:
    keys = _rows(conn, search_world, 'SELECT item_key FROM items WHERE project_id = %s LIMIT 30')
    item_table = search_world.item_space.vector_table
    found, plans = run_real(
        conn, search_world.project, lambda s: rr.keys_with_vector(s, item_table, keys)
    )
    assert found
    assert_plan(plans[0], never_scanned=(item_table.split('.', 1)[1],))
    box_table = search_world.box_space.vector_table
    found, plans = run_real(
        conn, search_world.project, lambda s: rr.box_ids_with_current_vector(s, box_table, keys)
    )
    assert found
    assert_plan(
        plans[0],
        never_scanned=(
            box_table.split('.', 1)[1],
            'box_state',
            'item_state',
        ),
    )


def test_the_items_of_a_photo_read_the_photo_rank_index_and_each_detection_by_key(
    conn, search_world
) -> None:
    photo = _rows(conn, search_world, 'SELECT photo_key FROM items WHERE project_id = %s LIMIT 1')[
        0
    ]
    found, plans = run_real(conn, search_world.project, lambda s: rr.photo_items(s, photo, 'set'))
    assert found
    assert_plan(
        plans[0],
        never_scanned=(
            'item_state',
            'detections',
        ),
    )


def test_the_items_to_classify_read_the_photo_index_and_each_detection_by_key(
    conn, search_world
) -> None:
    photos = _rows(conn, search_world, 'SELECT photo_key FROM items WHERE project_id = %s LIMIT 20')
    found, plans = run_real(conn, search_world.project, lambda s: rr.items_to_classify(s, photos))
    assert found
    assert len(plans) == 1
    assert_plan(plans[0], never_scanned=('item_state', 'detections'))


def test_the_vlm_counts_and_page_read_the_project(conn, search_world) -> None:
    sources = ['vlm']
    (total, _locked, _eligible), plans = run_real(
        conn, search_world.project, lambda s: rr.vlm_counts(s, search_world.project, WHERE, sources)
    )
    assert total > 0
    assert 'item_state' in plans[0], plans[0]
    _, plans = run_real(
        conn,
        search_world.project,
        lambda s: rr.vlm_eligible_page(s, search_world.project, WHERE, sources, after=0, limit=50),
    )
    assert_plan(plans[0], never_scanned=('class_opinions',))

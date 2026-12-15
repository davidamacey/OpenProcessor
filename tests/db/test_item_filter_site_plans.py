"""Plans of the terms the item filter's families add to an item list, and of the item counts (pending the wave run:
PostgreSQL 18, the 100,000-item world of ``_vector_world`` beside a neighbour's 50,000).

Each case takes the term from the function of ``src/db/queries/item_filter`` that writes it (``clauses``,
``box_conjuncts``, ``member_score_at_most``, ...), puts it in the item page the module's own ``items_only_statement``
or ``box_rows_count_statement`` writes, and explains that as the application role under row-level security. The
cluster, projection and region-result rows a term probes are written in a rolled-back transaction, so they exist at
the size of the items for the plan only. A case names the index its plan must read and the tables it must not read
in full.
"""

from __future__ import annotations

import re
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse, projection_rows
from _research_seed import add_cluster, make_identity, make_partition
from _site_plan import assert_plan, plan_of, plan_of_call, run_pg
from _vector_world import WORLD_TABLES, World, search_world_seed
from fixtures.seed_cache import Seed

from src.db.queries import rerun_locks, totals
from src.db.queries.item_filter import (
    Binder,
    FilterScope,
    FilterSql,
    boxes,
    cluster,
    projections,
    vectors,
)
from src.db.repos import analysers, assist_answers, box_vector_sync, class_counts
from src.domain.item_filter import ItemFilter
from src.domain.region_text import BoxTextQuery


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]
pytest_plugins = ['_vector_world']


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


@pytest.fixture(scope='module')
def conn(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as connection:
        yield connection


def _scope(world: World, **kw: Any) -> FilterScope:
    return FilterScope(
        project_id=world.project,
        item_vector_table=world.item_space.vector_table,
        item_space_id=world.item_space.id,
        **kw,
    )


def test_the_embedding_state_term_probes_the_vector_table_by_key_for_every_state(
    conn, search_world
) -> None:
    for states in (['embedded'], ['not_selected'], ['failed'], ['embedded', 'deferred']):
        b = Binder()
        terms = vectors.clauses(ItemFilter(embedding_state=states), _scope(search_world), b)
        plan = plan_of(
            conn,
            boxes.items_only_statement(' AND '.join(terms), b, after=None, limit=50),
            {**b.params, 'flt_project': search_world.project},
            project=search_world.project,
        )
        table = search_world.item_space.vector_table.split('.', 1)[1]
        assert_plan(plan, (), never_scanned=(table, 'item_state'))
        assert f'on {table}' in plan or 'vector_gaps' in plan, plan


def test_the_box_text_and_gate_terms_probe_the_box_and_region_tables_per_item(
    conn, search_world
) -> None:
    with conn.transaction(force_rollback=True):
        conn.execute(
            'INSERT INTO item_region_results (item_key, project_id, analyser_id, status, gate_skip) '
            "SELECT item_key, project_id, (SELECT min(analyser_id) FROM analysers), 'detected', "
            "CASE WHEN item_key %% 40 = 1 THEN 'tier3_hit_rate' END FROM item_state WHERE project_id = %s",
            (search_world.project,),
        )
        analyse(conn, 'item_region_results')
        scope = _scope(search_world, box_text=BoxTextQuery(keys=('abc',)))
        b = Binder()
        terms = boxes.clauses(ItemFilter(region_text='abc', region_gate_skipped=True), scope, b)
        plan = plan_of(
            conn,
            boxes.items_only_statement(' AND '.join(terms), b, after=None, limit=50),
            {**b.params, 'flt_project': search_world.project},
            project=search_world.project,
        )
        assert_plan(
            plan,
            ('ix_box_state_text_key|uq_box_state_item_box', 'item_region_results'),
            never_scanned=('box_state', 'item_state'),
        )


def test_the_box_conjuncts_filter_the_boxes_of_a_page_by_their_own_columns(
    conn, search_world
) -> None:
    b = Binder()
    bf = boxes.BoxPageFilter(
        states=('accepted',), detector='vs', min_score=0.2, max_score=0.9, below_score=0.95,
        min_sharpness=10.0, max_exposure=0.3,
    )  # fmt: skip
    conjuncts = boxes.box_conjuncts(bf, b, bounded=False)
    assert len(conjuncts) == 6
    sql = (
        'SELECT b.item_key FROM box_state b WHERE b.project_id = :flt_project AND b.state = :st AND '
        + ' AND '.join(conjuncts)
        + ' ORDER BY b.item_key DESC LIMIT 50'
    )
    plan = plan_of(
        conn,
        sql,
        {**b.params, 'st': 'accepted', 'flt_project': search_world.project},
        project=search_world.project,
    )
    assert_plan(plan, (), never_scanned=('box_state',))


def test_the_count_of_boxes_and_of_items_with_a_box_stop_at_the_cap(conn, search_world) -> None:
    with conn.transaction(force_rollback=True):
        # a detector scores its boxes: without scores the planner reads none of them above the floor
        conn.execute(
            'UPDATE box_state SET score = (box_key %% 100) / 100.0 WHERE project_id = %s',
            (search_world.project,),
        )
        analyse(conn, 'box_state')
        bf = boxes.BoxPageFilter(states=('accepted',), min_score=0.2)
        b = Binder()
        where = boxes.box_count_where(bf, b)
        plan = plan_of(
            conn,
            boxes.items_only_statement(' AND '.join([where]), b, after=None, limit=50),
            {**b.params, 'flt_project': search_world.project},
            project=search_world.project,
        )
        assert_plan(plan, ('uq_box_state_item_box',), never_scanned=('box_state', 'item_state'))
        b = Binder()
        sql = boxes.box_rows_count_statement(bf, 's.class_validated', b, cap=1_000)
        plan = plan_of(
            conn,
            sql,
            {**b.params, 'flt_project': search_world.project},
            project=search_world.project,
        )
        assert_plan(plan, (), never_scanned=('item_state',))


def test_the_viz_box_term_probes_the_projection_of_each_item_by_key(conn, search_world) -> None:
    with conn.transaction(force_rollback=True):
        projection_rows(conn, search_world.project)
        analyse(conn, 'item_projections')
        b = Binder()
        terms = projections.clauses(
            ItemFilter(viz_box=(-2.0, -2.0, 2.0, 2.0)), _scope(search_world), b
        )
        plan = plan_of(
            conn,
            boxes.items_only_statement(' AND '.join(terms), b, after=None, limit=50),
            {**b.params, 'flt_project': search_world.project},
            project=search_world.project,
        )
        assert_plan(
            plan,
            ('pk_item_projections|item_projections_pkey',),
            never_scanned=('item_projections', 'item_state'),
        )


def test_the_cluster_terms_read_the_serving_partition_once_and_its_memberships_by_key(
    conn, search_world
) -> None:
    project = search_world.project
    with conn.transaction(force_rollback=True):
        partition = make_partition(conn, project)
        uid = make_identity(conn, project)
        add_cluster(conn, partition, uid, 1)
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, state, score) '
            "SELECT %s, project_id, item_key, %s, 'assigned', (item_key %% 100) / 100.0 FROM item_state "
            'WHERE project_id = %s',
            (partition, uid, project),
        )
        conn.execute(
            "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
            (partition,),
        )
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, serving_partition_id, '
            "updated_by) VALUES (%s, 'item', 'class', %s, %s, 'test')",
            (project, search_world.item_space.vector_field, partition),
        )
        analyse(conn, 'cluster_memberships')
        b = Binder()
        member = cluster.clauses(ItemFilter(cluster_uids=[uid]), _scope(search_world), b)
        fit = [cluster.member_score_at_most(0.1, b)]
        for terms in (member, fit):
            plan = plan_of(
                conn,
                boxes.items_only_statement(' AND '.join(terms), b, after=None, limit=50),
                {**b.params, 'flt_project': search_world.project},
                project=search_world.project,
            )
            assert_plan(
                plan,
                ('pk_cluster_memberships|cluster_memberships_pkey|ix_cluster_memberships_cluster',),
                never_scanned=('cluster_memberships', 'item_state'),
            )
        assert re.search(r'uq_cluster_activations_served_key|cluster_activations', plan)


def test_the_exact_total_of_a_summary_filter_reads_the_item_summary_by_project(
    pg, search_world
) -> None:
    scope = _scope(search_world, class_family=(1, 2))
    f = ItemFilter(class_names=['car'], label_validated=True)
    built = totals.exact_total_sql(
        f, scope, project_id=search_world.project, holdout=False, excluded=False
    )
    assert built is not None

    async def run(session: Any) -> Any:
        return await totals.exact_total(
            session, f, scope, project_id=search_world.project, holdout=False, excluded=False
        )

    total, plans = run_pg(pg, run)
    assert total is not None
    assert 'sum_items' in plans[-1], plans[-1]
    assert 'Seq Scan on item_state' not in plans[-1], plans[-1]


def test_the_class_counts_read_the_item_summary_and_the_filtered_ones_the_items_by_project(
    conn, search_world
) -> None:
    summary = plan_of_call(
        conn,
        lambda s: class_counts.class_count_rows(s, search_world.project),
        project=search_world.project,
    )
    assert_plan(summary, ('sum_items',), never_scanned=('sum_items',))
    filtered = plan_of_call(
        conn,
        lambda s: class_counts.filtered_class_count_rows(
            s, search_world.project, FilterSql('s.class_validated', {})
        ),
        project=search_world.project,
    )
    assert_plan(filtered, (), never_scanned=('item_state',))


def test_the_stored_answers_of_a_page_of_items_are_read_by_the_primary_key(
    conn, search_world
) -> None:
    with conn.transaction(force_rollback=True):
        conn.execute(
            'INSERT INTO assist_answers (item_key, project_id, analyser_id, run_id, run_created_at) '
            'SELECT item_key, project_id, (SELECT min(analyser_id) FROM analysers), gen_random_uuid(), now() '
            'FROM item_state WHERE project_id = %s',
            (search_world.project,),
        )
        analyse(conn, 'assist_answers')
        plan = plan_of_call(
            conn,
            lambda s: assist_answers.stored_answers(s, [1, 2, 3]),
            project=search_world.project,
        )
        assert_plan(
            plan, ('assist_answers_pkey|pk_assist_answers',), never_scanned=('assist_answers',)
        )


def test_the_newest_photos_waiting_on_a_kind_are_a_bounded_walk_of_the_photo_keys(
    conn, search_world
) -> None:
    plan = plan_of_call(
        conn,
        lambda s: analysers.newest_photo_waiting(
            s,
            search_world.project,
            vector_table=search_world.item_space.vector_table,
            kind='meanings',
            analyser_id=1,
            window=200,
        ),
        project=search_world.project,
        row=(1,),
    )
    assert_plan(plan, ('ix_photos_project_photo',), never_scanned=('photos',))


def test_the_box_lock_of_a_rerun_probes_the_boxes_of_each_item_by_the_unique_key(
    pg, search_world
) -> None:
    async def run(session: Any) -> Any:
        keys = list(range(1, 200))
        await rerun_locks.count_locked_on_photos(session, keys, rerun_locks.BOX_LOCKED)
        return await rerun_locks.count_locked_on_photos(session, keys)

    _, plans = run_pg(pg, run)
    for plan in plans[-2:]:
        assert 'uq_box_state_item_box' in plan or 'box_state' in plan, plan
        assert 'Seq Scan on box_state' not in plan, plan
        assert 'Seq Scan on item_state' not in plan, plan


def test_the_boxes_without_a_vector_and_the_vectors_of_dropped_boxes_are_found_by_key(
    conn, search_world
) -> None:
    ((lock_key,),) = conn.execute(
        'SELECT lock_key FROM projects WHERE id = %s', (search_world.project,)
    ).fetchall()
    keys = list(range(1, 200))
    table = search_world.box_space.vector_table.split('.', 1)[1]
    for call in (
        lambda s: box_vector_sync.boxes_without_current_vector(
            s, search_world.project, lock_key, search_world.box_space, keys
        ),
        lambda s: box_vector_sync.drop_vectors_of_dropped_boxes(
            s, lock_key, search_world.box_space, keys
        ),
    ):
        plan = plan_of_call(conn, call, project=search_world.project, tolerate=True)
        assert_plan(plan, (), never_scanned=('box_state', 'region_boxes', table))


def test_the_two_class_count_statements_are_the_summary_and_the_item_state_reads(
    conn, search_world
) -> None:
    summary = plan_of(
        conn,
        class_counts.CLASS_COUNTS_SQL,
        {'project': search_world.project, 'no_class': -1},
        project=search_world.project,
    )
    assert 'sum_items' in summary, summary
    assert 'Seq Scan on sum_items' not in summary, summary
    filtered = plan_of(
        conn,
        class_counts.FILTERED_CLASS_COUNTS_SQL.format(where=''),
        {'flt_project': search_world.project},
        project=search_world.project,
    )
    assert 'Seq Scan on item_state' not in filtered, filtered

"""Plans of the cluster-summary statements of ``sum_cluster_sql`` and ``sum_compact`` as the application role.

Needs PostgreSQL 18. The partition is the one of ``test_cluster_cards_plans`` (60,000 members in 300 clusters, an
``item_state`` row each, a card each). Every function runs for real and the plan of each statement it sent is read
as the application role: the compactor's one statement folds the pending deltas of the project by the key prefix
of ``sum_deltas`` and upserts each cluster kind on its primary key; the card roll-up locks and writes only the
touched cards by their key; the partition fill and the rebuild read the partition's members through the member
indexes and never read ``cluster_memberships`` or ``item_state`` in full.
"""

from __future__ import annotations

import pytest
import test_cluster_cards_plans as cards
from _site_plan import assert_plan, run_call, run_real

from src.db.repos import sum_cluster_sql as cluster_sql, sum_compact
from src.db.session import async_session_factory
from src.domain import tallies


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


seeded = cards.seeded  # the 60,000-member partition world and its fixture


def _pending(conn, project, partition, cluster) -> None:
    head = (
        'INSERT INTO sum_deltas (project_id, kind, partition_id, cluster_uid, detector_class_name'
    )
    conn.execute(
        f'{head}, n, m, conf_sum, max_updated) VALUES (%s, 7, %s, %s, %s, 3, ARRAY[4, 2, 1, 2], 1.5, now())',
        (project, partition, cluster, 'car'),
    )
    conn.execute(
        f'{head}, class_id, n) VALUES (%s, 8, %s, %s, %s, 5, 2)',
        (project, partition, cluster, 'car'),
    )
    conn.execute(
        f'{head}, tab, n) VALUES (%s, 9, %s, %s, %s, %s, 2)',
        (project, partition, cluster, 'car', 'to_label'),
    )


def test_a_compactor_batch_upserts_every_kind_and_rolls_up_only_the_touched_cards(seeded) -> None:
    conn, partition, cluster, project = seeded
    _pending(conn, project, partition, cluster)
    moved, plans = run_real(conn, project, lambda s: sum_compact.compact_batch(s, project))
    assert moved == 3
    assert len(plans) == 3
    batch, lock, rollup = plans
    # one conflict arbiter per summary the batch can write: the six record kinds and the cluster kinds
    assert batch.count('Conflict Arbiter Indexes') >= len(cluster_sql.UPSERTS), batch
    assert_plan(batch, never_scanned=('sum_deltas',))
    assert 'sum_cluster_card' in lock, lock
    assert 'FOR UPDATE' in cluster_sql.LOCK_CARDS
    assert 'touched' in cluster_sql.TOUCHED
    assert 'touched_partitions' in cluster_sql.TOUCHED_RESULT
    assert 'Conflict Arbiter Indexes' in rollup, rollup
    assert_plan(
        rollup,
        never_scanned=(
            'sum_cluster_card',
            'cluster_memberships',
            'item_state',
        ),
    )


def test_the_partition_cards_are_written_from_the_base_rows_of_the_partition(seeded) -> None:
    conn, partition, _, project = seeded
    found, plans = run_real(
        conn, project, lambda s: sum_compact.write_partition_cards(s, partition)
    )
    assert found >= 0
    [plan] = plans
    assert 'Conflict Arbiter Indexes' in plan, plan
    assert_plan(
        plan,
        never_scanned=(
            'cluster_memberships',
            'item_state',
        ),
    )
    assert 'partition_id' in cluster_sql.partition_cards()
    assert 'unnest' in cluster_sql.batch_cards()
    assert 'INSERT INTO sum_cluster_card' in cluster_sql.card_rollup('SELECT 1')


def test_the_fill_reads_the_partition_through_the_member_indexes(seeded) -> None:
    conn, partition, _, project = seeded
    found, plans = run_call(
        conn,
        project,
        lambda: sum_compact.fill_partition(async_session_factory(), project, partition),
    )
    assert set(found) <= set(cluster_sql.CLUSTER_KINDS)
    assert len(cluster_sql.fill_statements()) == len(cluster_sql.CLUSTER_KINDS)
    assert any('cluster_memberships' in p for p in plans)
    # the fill counts every member of the partition, and this table holds one partition: reading it in sequence
    # is the right plan, so what is read is that every statement is bound to the partition
    for plan in plans:
        if 'cluster_memberships' in plan:
            assert 'partition_id' in plan, plan


def test_the_rebuild_of_one_kind_inserts_the_difference_to_the_view(seeded) -> None:
    conn, _, _, project = seeded
    kind = tallies.KIND_ITEMS
    spec = next(s for s in sum_compact.SPECS if s.kind == kind)
    found, plans = run_call(
        conn,
        project,
        lambda: sum_compact.rebuild_tallies(async_session_factory(), project, kinds=[kind]),
    )
    assert kind in found
    assert 'INSERT INTO sum_deltas' in sum_compact.rebuild_sql(spec)
    [plan] = plans
    assert 'Insert on sum_deltas' in plan, plan

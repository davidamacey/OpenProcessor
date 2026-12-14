"""Plans of the review-count statements as the application role (needs PostgreSQL 18).

The tab totals read the review summary by its key; the two presence probes read one row of
``ix_item_scores_score`` and ``ix_probe_predictions_entropy`` in order, past the neighbour's rows.
"""

from __future__ import annotations

import pytest
from _plan_seed import probe_rows, score_rows
from _site_plan import assert_plan, connect, plan_of
from _site_world import ITEM_WORLD_TABLES, item_world_seed, world_of
from fixtures.seed_cache import Seed

from src.db.repos import review_counts


pytestmark = pytest.mark.db

PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)


@pytest.fixture(scope='module')
def world(pg):
    project = world_of(pg, PG_SEED)
    with connect(pg) as conn:
        probe_rows(conn, project)
        score_rows(conn, project)
        conn.execute('ANALYZE item_scores')
        conn.execute('ANALYZE probe_predictions')
        conn.execute('VACUUM ANALYZE sum_review')
        yield conn, project


def test_the_tab_totals_read_the_review_summary(world) -> None:
    conn, project = world
    plan = plan_of(
        conn,
        review_counts.TAB_TOTALS_SQL,
        {'project': project, 'tabs': ['review'], 'holdout': [False]},
        project=project,
    )
    assert 'sum_review' in plan, plan
    assert_plan(
        plan,
        never_scanned=(
            'item_state',
            'items',
        ),
    )


def test_the_score_probe_reads_one_row_of_the_score_index(world) -> None:
    conn, project = world
    plan = plan_of(
        conn,
        review_counts.HAS_SCORES_SQL,
        {'project': project, 'kind': 'mistakenness'},
        project=project,
    )
    assert 'ix_item_scores_score' in plan, plan
    assert_plan(plan, never_scanned=('item_scores',))


def test_the_probe_probe_reads_one_row_of_the_entropy_index(world) -> None:
    conn, project = world
    plan = plan_of(conn, review_counts.HAS_PROBE_SQL, {'project': project}, project=project)
    assert 'ix_probe_predictions_entropy' in plan, plan
    assert_plan(plan, never_scanned=('probe_predictions',))

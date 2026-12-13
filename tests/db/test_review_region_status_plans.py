"""Plans of the regions queue under a ``region_status``: its total, hidden counts and first page read
an index and never scan ``item_state`` (15b P1, P4).

Under a status the queue is not a tab, so its predicate rides as the list's own conjuncts
(``review_filter``) and the total is counted, not summed. The project holds ``PLAN_ROWS`` objects
beside another of the same size; a hundredth of them are verifier-rejected."""

from __future__ import annotations

import asyncio
import uuid

import psycopg
import pytest
from _item_read_support import PlanSession, seed_plan_world, seeded_project
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.item_filter import FilterScope, item_filter_sql, visibility_clauses
from src.db.queries.item_filter.review import REGION_STATUS_FILTERS, region_status_sql
from src.db.repos.item_reads import hidden_counts_rows, object_sort, read_item_page
from src.domain.item_filter import ItemFilter
from src.services.curation.list_counts import first_page_totals


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

EXTRA = visibility_clauses(include_test=False, include_excluded=False)
STATUSES = [s for s in REGION_STATUS_FILTERS if s != 'all']


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = seed_plan_world(conn)
    conn.execute(
        'UPDATE item_state SET region_count = 1, region_status = CASE WHEN item_key %% 100 = 0 '
        "THEN 'verify_rejected' ELSE 'detected' END, "
        'region_rejected_count = (item_key %% 100 = 0)::int WHERE project_id = %s',
        (project,),
    )
    conn.execute('VACUUM ANALYZE item_state')
    return {'project': str(project)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'sum_items'))


@pytest.fixture(scope='module')
def region_world(pg):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seeded = seeded_project(conn)
        if seeded is not None:
            yield conn, seeded
            return
        yield conn, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def _check(plans: list[str], status: str) -> None:
    """The rejected statuses are sparse: no statement scans the table and the count reads
    ``ix_item_state_region_rejected``. ``detected`` is dense, so its capped count is a scan that stops
    at ``TOTAL_CAP + 1`` matches (a Limit over the scan). A hidden count of the excluded items under a
    predicate that has ``NOT excluded`` is provably empty and reads the excluded index."""
    assert plans
    if status == 'detected':
        for plan in plans:
            assert 'Seq Scan on item_state' not in plan or 'Limit' in plan, plan
        return
    for plan in plans:
        assert 'Seq Scan on item_state' not in plan, plan
        assert 'Index' in plan, plan
    assert any('ix_item_state_region_rejected' in plan for plan in plans), plans


@pytest.mark.parametrize('status', STATUSES)
def test_the_first_page_counts_and_reads_a_status_on_an_index(region_world, pg_env, status) -> None:
    conn, project = region_world
    extra_filter = [region_status_sql(status)]
    f, scope = ItemFilter(), FilterScope()
    where = item_filter_sql(f, scope, extra=[*EXTRA, *extra_filter])
    session = PlanSession(conn)
    counts = asyncio.run(
        first_page_totals(
            session, project, f, scope, where, include_test=False, include_excluded=False,
            extra_filter=extra_filter,
        )
    )  # fmt: skip
    asyncio.run(
        read_item_page(
            session, project, f, scope, object_sort('updated_at:desc'), state=None, limit=60,
            total=counts.total, extra=[*EXTRA, *extra_filter],
        )
    )  # fmt: skip
    _check(session.plans, status)


@pytest.mark.parametrize('status', STATUSES)
def test_the_hidden_counts_of_a_status_read_an_index(region_world, pg_env, status) -> None:
    conn, project = region_world
    session = PlanSession(conn)
    asyncio.run(
        hidden_counts_rows(
            session, project, ItemFilter(), FilterScope(), include_test=False,
            include_excluded=False, extra_filter=[region_status_sql(status)],
        )
    )  # fmt: skip
    _check(session.plans, status)

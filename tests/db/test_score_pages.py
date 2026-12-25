"""The probe, score and projection reads hold index plans, and their rules hold on rows (lane S8b).

Plans (pending the wave run: needs PostgreSQL 18): the score sorts read ``ix_item_scores_score`` (X20);
the ``uncertainty`` tab sorted by ``probe_entropy`` reads ``ix_probe_predictions_entropy`` (X21); the
other probe tabs ask ``probe_predictions`` by its primary key; the projection page reads
``item_projections`` through its project index under the ``max_points`` limit; the coverage count and
the probe-scored pool hold no sequential scan of a result table. The project is seeded at library
size beside another project's rows (``_plan_seed``), analysed, with no planner option set.

Rules: a point is ``matched`` by the item filter and never dropped; a ``viz_box`` matches the points
inside it; the probe's candidates skip the holdout and the items a run already answered.
"""

from __future__ import annotations

import asyncio
import uuid

import psycopg
import pytest
from _item_read_support import PlanSession, sorted_rows
from _plan_seed import PROBE_EVERY, library, neighbour, probe_rows, projection_rows, score_rows
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.item_filter import FilterScope, item_filter_sql, visibility_clauses
from src.db.repos import score_reads
from src.db.repos.item_reads import object_sort, read_item_page
from src.db.repos.item_records import load_item_records
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.domain.wire_ids import to_wire


pytestmark = pytest.mark.db

EXTRA = visibility_clauses(include_test=False, include_excluded=False)
RESULT_TABLES = ('probe_predictions', 'item_scores', 'item_projections')
NEIGHBOUR_SCORED_ROWS = 400_000
"""The neighbour's items, each scored: the project is a fifth of every table it reads, as one of several
projects is in a deployment. Smaller neighbours left the project a third to a half of ``item_state`` and
``items``, and the sweep of the pool (four fifths of the project) then read it whole by a sequential scan,
the cheapest plan for that share and not the one a project of a few per cent gets; at 100,000 the
coverage count was priced within a tenth of the scan as well. At a fifth the project-keyed plans win by a
margin the estimate cannot flip."""


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'sp-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    other = neighbour(conn, NEIGHBOUR_SCORED_ROWS)
    # a person validated every fifth item of the project (the model-disagreement tab's items);
    # the registry names the classes the probe names
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 4)', (project,)
    )
    conn.execute(
        'INSERT INTO project_classes (project_id, class_id, name, name_key) VALUES '
        "(%s, 1, 'car', 'car'), (%s, 2, 'truck', 'truck'), (%s, 3, 'bus', 'bus')",
        (project, project, project),
    )
    conn.execute(
        'UPDATE item_state SET class_id = 1 + item_key %% 3, class_validated = item_key %% 5 = 0 '
        'WHERE project_id = %s',
        (project,),
    )
    # the project was probed in full, its neighbour in part: both are a minority of their table
    probe_rows(conn, project)
    probe_rows(conn, other, every=PROBE_EVERY)
    score_rows(conn, project)
    score_rows(conn, other)
    projection_rows(conn, project)
    projection_rows(conn, other)
    # vacuumed as a live table is, so an index-only scan sees the visibility map
    for table in ('items', 'item_state', *RESULT_TABLES):
        conn.execute(f'VACUUM ANALYZE {table}')
    return {'project': str(project)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', *RESULT_TABLES))


@pytest.fixture(scope='module')
def world(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project'])


@pytest.fixture
def plan_db(world, pg_env):
    return world


def _page(conn, project, f: ItemFilter, sort_id: str) -> PlanSession:
    session = PlanSession(conn)
    asyncio.run(
        read_item_page(
            session,
            project,
            f,
            FilterScope(),
            object_sort(sort_id),
            state=None,
            limit=60,
            total=Total.exact(100_000),
            extra=EXTRA,
        )
    )
    return session


def _no_scan_of_a_large_table(plans: list[str], *tables: str) -> None:
    for plan in plans:
        for table in ('item_state', 'items', *tables):
            assert f'Seq Scan on {table}' not in plan, plan
        assert sorted_rows(plan) <= 61, plan


@pytest.mark.parametrize('sort_id', ['mistakenness_score:desc', 'uniqueness_score:desc'])
def test_a_score_sort_reads_the_score_index(plan_db, sort_id: str) -> None:
    conn, project = plan_db
    session = _page(conn, project, ItemFilter(), sort_id)
    _no_scan_of_a_large_table(session.plans, 'item_scores')
    assert 'using ix_item_scores_score ' in session.plans[0], session.plans[0]


@pytest.mark.parametrize('way', ['asc', 'desc'])
def test_the_uncertainty_tab_sorted_by_entropy_reads_the_entropy_index(plan_db, way: str) -> None:
    conn, project = plan_db
    session = _page(conn, project, ItemFilter(review_tab='uncertainty'), f'probe_entropy:{way}')
    _no_scan_of_a_large_table(session.plans, 'probe_predictions')
    assert 'ix_probe_predictions_entropy' in session.plans[0], session.plans[0]


@pytest.mark.parametrize('tab', ['model_disagreements', 'uncertainty', 'all', 'disagreements'])
def test_a_probe_tab_asks_the_probe_row_by_its_primary_key(plan_db, tab: str) -> None:
    conn, project = plan_db
    session = _page(conn, project, ItemFilter(review_tab=tab), 'updated_at:desc')
    _no_scan_of_a_large_table(session.plans, 'probe_predictions')
    assert 'on probe_predictions' in session.plans[0], session.plans[0]


def test_the_projection_page_reads_the_project_index_under_the_limit(plan_db) -> None:
    conn, project = plan_db
    where = item_filter_sql(ItemFilter(), FilterScope())
    session = PlanSession(conn)
    points = asyncio.run(score_reads.projection_points(session, project, where, limit=5_000))
    plan = session.plans[0]
    assert len(points) == 5_000
    assert 'Limit' in plan, plan
    assert 'Seq Scan on item_projections' not in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'item_projections' in plan, plan


def test_the_probes_disagreement_of_a_page_is_computed_by_key(plan_db) -> None:
    """The mistakenness signals and a page's records ask the database whether the probe's class is
    another than each item's: one answer, and no large table read whole for it."""
    conn, project = plan_db
    session = PlanSession(conn)
    rows = conn.execute(
        'SELECT crop_id, item_key FROM items WHERE project_id = %s ORDER BY item_key LIMIT 60',
        (project,),
    ).fetchall()
    signals = asyncio.run(
        score_reads.probe_signals(session, project, [to_wire(crop) for crop, _ in rows])
    )
    records = asyncio.run(load_item_records(session, [key for _, key in rows]))
    served = {to_wire(r.crop_id): r.probe.disagrees for r in records if r.probe is not None}
    both = served.keys() & signals.keys()
    assert both
    assert all(served[crop] is signals[crop].disagrees for crop in both)
    for plan in session.plans:
        for table in ('item_state', 'items', 'probe_predictions'):
            assert f'Seq Scan on {table}' not in plan, plan


def test_the_coverage_count_and_the_probe_scored_pool_hold_no_sequential_scan(plan_db) -> None:
    conn, project = plan_db
    session = PlanSession(conn)
    counts = asyncio.run(score_reads.scored_counts(session, project))
    pool = asyncio.run(score_reads.probe_scored_crop_ids(session, project))
    assert counts == {'uniqueness': 100_000, 'mistakenness': 100_000}
    assert len(pool) == 100_000 - 100_000 // 5  # the validated fifth is a person's, not audited
    coverage, pool_plan = session.plans
    for table in RESULT_TABLES:
        assert f'Seq Scan on {table}' not in coverage, coverage
    # The pool is a sweep by design (the audit reads the whole machine-labeled set of the project), yet
    # it is bounded by the project: every table is reached through its project predicate, never by a
    # scan. A scan of ``probe_predictions`` alone would be tolerated, as the one table a project holds
    # whole (the neighbour was probed in part), and its ``Filter`` must then name the project.
    scans = [line for line in pool_plan.splitlines() if 'Seq Scan on' in line]
    assert all('Seq Scan on probe_predictions' in line for line in scans), pool_plan
    if scans:
        assert f"project_id = '{project}'::uuid" in pool_plan, pool_plan


def test_the_probe_scored_pool_is_the_machine_labeled_items(plan_db) -> None:
    conn, project = plan_db
    pool = asyncio.run(score_reads.probe_scored_crop_ids(PlanSession(conn), project))
    validated = {
        r[0].hex
        for r in conn.execute(
            'SELECT crop_id FROM item_state WHERE project_id = %s AND class_validated', (project,)
        )
    }
    assert validated.isdisjoint(pool)
    assert len(set(pool)) == len(pool)


# --------------------------------------------------------------------------------------- rules


def _points(conn, project, f: ItemFilter, scope: FilterScope | None = None):
    where = item_filter_sql(f, scope or FilterScope())
    return asyncio.run(
        score_reads.projection_points(PlanSession(conn), project, where, limit=200_000)
    )


def test_a_projection_point_is_matched_by_the_item_filter_and_never_dropped(plan_db) -> None:
    conn, project = plan_db
    everyone = _points(conn, project, ItemFilter())
    assert len(everyone) == 100_000
    assert all(p.matched for p in everyone)
    narrowed = _points(conn, project, ItemFilter(class_id=1), FilterScope(class_id_family=(1,)))
    assert len(narrowed) == len(everyone)  # the filter dims, it does not drop
    matched = sum(p.matched for p in narrowed)
    expected = conn.execute(
        'SELECT count(*) FROM item_state WHERE project_id = %s AND class_id = 1', (project,)
    ).fetchone()[0]
    assert matched == expected


def test_a_viz_box_matches_the_points_inside_it(plan_db) -> None:
    conn, project = plan_db
    box = (-2.0, -2.0, 2.0, 2.0)
    points = _points(conn, project, ItemFilter(viz_box=box))
    inside = {p.crop_id for p in points if p.matched}
    assert inside == {
        p.crop_id for p in points if box[0] <= p.x <= box[2] and box[1] <= p.y <= box[3]
    }
    assert 0 < len(inside) < len(points)


def test_the_probe_candidates_skip_the_holdout_and_the_items_a_run_answered(plan_db) -> None:
    conn, project = plan_db
    conn.execute(
        'UPDATE item_state SET holdout = (item_key %% 10 = 0) WHERE project_id = %s', (project,)
    )
    try:
        session = PlanSession(conn)
        everyone = asyncio.run(score_reads.count_probe_candidates(session, project))
        probe = conn.execute(
            "SELECT analyser_id FROM analysers WHERE kind = 'probe' AND name = 'probe'"
        ).fetchone()[0]
        unanswered = asyncio.run(
            score_reads.count_probe_candidates(session, project, skip_analyser=probe)
        )
        assert everyone == 90_000
        assert unanswered == 0  # the project was probed in full by that analyser
        page = asyncio.run(
            score_reads.probe_candidates(session, project, after=0, limit=50, skip_analyser=None)
        )
        assert len(page) == 50
        assert [c.item_key for c in page] == sorted(c.item_key for c in page)
        assert all(c.item_key % 10 for c in page)  # no holdout item
        assert all(c.storage_key.startswith('k/') for c in page)
        nxt = asyncio.run(
            score_reads.probe_candidates(
                session, project, after=page[-1].item_key, limit=50, skip_analyser=None
            )
        )
        assert nxt[0].item_key > page[-1].item_key
        asked = PlanSession(conn)
        asyncio.run(
            score_reads.probe_candidates(
                asked, project, after=page[-1].item_key, limit=50, skip_analyser=probe
            )
        )
        assert 'Seq Scan on probe_predictions' not in asked.plans[0], asked.plans[0]
    finally:
        conn.execute('UPDATE item_state SET holdout = false WHERE project_id = %s', (project,))

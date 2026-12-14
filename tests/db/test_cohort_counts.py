"""Training-cohort counts read from the record, and the plan of the grouped count (pending the wave
run: needs PostgreSQL 18).

The behaviour tests run ``cohort_totals`` and ``cohort_summary_counts`` as the application role over
the eight items of ``_candidate_world``; the mode predicates are
``tests/curation/test_training_candidates.py`` and the page rows ``tests/db/test_training_candidates.py``.
The plan test reads the grouped count by class on a project of 100,000 objects beside another's,
with the planner at its defaults.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _candidate_world import PROFILE, build_world
from _item_read_support import seed_plan_world, seeded_project
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries import totals
from src.db.queries.item_filter import FilterScope, FilterSql, item_filter_sql, visibility_clauses
from src.db.queries.totals import count_items
from src.db.repos.cohort_counts import grouped_item_counts, grouped_statement
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter
from src.services.curation import cohort_counts
from src.services.curation.cohort_counts import CohortQuery, cohort_summary_counts, cohort_totals


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

MODES = (
    'detector_blind_spots',
    'low_conf_correct',
    'disagreement',
    'human_corrected',
    'false_positives',
)


# The product budgets (``COUNT_BUDGET_MS`` is 50 ms) are for a page a person waits on; a test that checks the counts
# must not depend on how busy the host is, so it reads them with a budget no host reaches. The tests of the budget
# itself pass their own (``test_a_count_over_its_budget_...``).
TEST_BUDGET_MS = 60_000


@pytest.fixture(autouse=True)
def _generous_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(totals, 'COUNT_BUDGET_MS', TEST_BUDGET_MS)
    monkeypatch.setattr(cohort_counts, 'GROUPED_BUDGET_MS', TEST_BUDGET_MS)


@pytest.fixture
def world(pg_env: Any) -> tuple[Any, uuid.UUID, list[int]]:
    return build_world(pg_env)


async def _totals(project: uuid.UUID, queries: list[CohortQuery]) -> list[Any]:
    async with async_session_factory()() as session:
        return await cohort_totals(session, project, queries, PROFILE)


@pytest.mark.asyncio
async def test_each_region_cohort_counts_the_items_with_a_matching_box(world: Any) -> None:
    _pg, project, _k = world

    totals = await _totals(project, [CohortQuery(ItemFilter(), m) for m in MODES])

    # one item per mode: the holdout item (k7) is in none of them
    assert [t.n for t in totals] == [1, 1, 1, 1, 1]
    assert not any(t.capped or t.unknown for t in totals)


@pytest.mark.asyncio
async def test_a_class_narrows_a_cohort_count(world: Any) -> None:
    _pg, project, _k = world

    in_class = await _totals(project, [CohortQuery(ItemFilter(class_id=2), 'low_conf_correct')])
    other = await _totals(project, [CohortQuery(ItemFilter(class_id=1), 'low_conf_correct')])

    assert (in_class[0].n, other[0].n) == (1, 0)


@pytest.mark.asyncio
async def test_a_crop_cohort_counts_what_the_crops_list_shows(world: Any) -> None:
    pg, project, _k = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT count(*) FROM item_state WHERE project_id = %s AND class_validated '
            'AND NOT holdout AND NOT excluded',
            (project,),
        ).fetchone()
    assert row is not None
    expected = row[0]

    [validated] = await _totals(project, [CohortQuery(ItemFilter(label_validated=True))])

    assert validated.n == expected > 0


@pytest.mark.asyncio
async def test_a_cohort_of_a_family_not_on_the_record_yet_is_unknown_and_the_others_are_counted(
    world: Any,
) -> None:
    """``open_vocab_set`` reads the open-vocabulary runs (lane S8d): it is served unknown, never zero
    and never a refusal of the whole matrix."""
    _pg, project, _k = world
    unmoved = CohortQuery(ItemFilter(open_vocab_set='run'))
    counted = CohortQuery(ItemFilter(label_validated=True))

    totals = await _totals(project, [unmoved, counted])
    async with async_session_factory()() as session:
        counts, _proposals = await cohort_summary_counts(
            session, project, [unmoved, counted], CohortQuery(ItemFilter()), PROFILE
        )

    assert totals[0].unknown
    assert totals[1].n > 0
    assert counts[0].groups_unknown
    assert counts[0].total.unknown
    assert counts[1].groups, 'the cohort the record can answer is counted'


@pytest.mark.asyncio
async def test_the_summary_counts_every_cohort_per_class_in_one_pass(world: Any) -> None:
    pg, project, k = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # three items the detector named but nobody classed: two 'truck', one 'bus'
        conn.execute(
            'UPDATE item_state SET class_id = NULL, class_validated = false, '
            'detector_class_name = %s WHERE item_key = ANY(%s)',
            ('truck', [k[3], k[5]]),
        )
        conn.execute(
            'UPDATE item_state SET class_id = NULL, class_validated = false, '
            "detector_class_name = 'bus' WHERE item_key = %s",
            (k[4],),
        )
    queries = [CohortQuery(ItemFilter(), m) for m in MODES]
    undecided = CohortQuery(ItemFilter(review_tab='to_label'))

    async with async_session_factory()() as session:
        counts, proposals = await cohort_summary_counts(
            session, project, queries, undecided, PROFILE
        )

    by_mode = dict(zip(MODES, counts, strict=True))
    # k0 (blind spot), k2 (low confidence), k6 (false positive) keep class 2; k4 and k5 lost theirs
    assert by_mode['detector_blind_spots'].groups == {2: 1}
    assert by_mode['low_conf_correct'].groups == {2: 1}
    assert by_mode['false_positives'].groups == {2: 1}
    assert by_mode['disagreement'].groups == {}
    assert by_mode['disagreement'].total.n == 1
    assert by_mode['human_corrected'].groups == {}
    assert proposals.total.n == 3
    assert proposals.groups == {'truck': 2, 'bus': 1}


@pytest.mark.asyncio
async def test_a_cohort_whose_filter_has_not_moved_is_unknown_and_the_others_still_count(
    world: Any,
) -> None:
    _pg, project, _k = world
    # open_vocab_set reads the open-vocabulary runs, which are not on the record yet
    unmoved = CohortQuery(ItemFilter(open_vocab_set='run'))
    moved = CohortQuery(ItemFilter(), 'detector_blind_spots')

    async with async_session_factory()() as session:
        counts, _undecided = await cohort_summary_counts(
            session,
            project,
            [unmoved, moved],
            CohortQuery(ItemFilter(review_tab='to_label')),
            PROFILE,
        )

    assert counts[0].total.unknown
    assert counts[0].groups_unknown
    assert counts[0].groups == {}
    assert counts[1].total.n == 1
    assert not counts[1].groups_unknown


@pytest.mark.asyncio
async def test_a_grouped_count_over_its_budget_answers_none_not_a_partial_matrix(
    world: Any,
) -> None:
    _pg, project, _k = world
    async with async_session_factory()() as session, project_tx(session, project):
        where = item_filter_sql(
            ItemFilter(),
            FilterScope(),
            extra=visibility_clauses(include_test=False, include_excluded=False),
        )

        # pg_sleep inside the statement's own filter makes every row slow
        slow = FilterSql(where.where + ' AND pg_sleep(0.05) IS NOT NULL', where.params)
        answered = await grouped_item_counts(
            session, project, slow, 'class_id', limit=10, budget_ms=1
        )

    assert answered is None


@pytest.mark.asyncio
async def test_a_count_over_its_budget_is_not_counted_and_inside_it_is_the_count(
    world: Any,
) -> None:
    _pg, project, _k = world
    async with async_session_factory()() as session, project_tx(session, project):
        where = item_filter_sql(
            ItemFilter(),
            FilterScope(),
            extra=visibility_clauses(include_test=False, include_excluded=False),
        )
        # pg_sleep inside the statement's own filter makes every row slow: 0.05 s each, so the one-millisecond
        # budget is always over and the test budget never
        slow = FilterSql(where.where + ' AND pg_sleep(0.05) IS NOT NULL', where.params)
        over = await count_items(session, project, slow, cap=100, budget_ms=1)
        inside = await count_items(session, project, slow, cap=100)
        fast = await count_items(session, project, where, cap=100)

    assert over.unknown
    assert not inside.unknown
    assert inside.n == fast.n > 0


# --- plans -----------------------------------------------------------------------------------


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    return {'project': str(seed_plan_world(conn))}


PG_SEED = Seed(_seed, defer_foreign_keys=('items', 'item_state', 'photos'))


@pytest.fixture(scope='module')
def plans(pg: Any) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seeded = seeded_project(conn)
        yield conn, (uuid.UUID(seed_handle(pg, PG_SEED)['project']) if seeded is None else seeded)


def test_the_grouped_count_by_class_reads_the_item_state_index_of_its_project(plans: Any) -> None:
    conn, project = plans
    where = item_filter_sql(ItemFilter(label_validated=True), FilterScope())
    sql = re.sub(r'(?<!:):([A-Za-z_]\w*)', r'%(\1)s', grouped_statement(where.where, 'class_id'))

    rows = app_explain(
        conn, 'EXPLAIN ' + sql, {**where.params, 'flt_project': project, 'cohort_group_limit': 5000}
    ).fetchall()
    plan = '\n'.join(r[0] for r in rows)

    assert 'Seq Scan on item_state' not in plan, plan

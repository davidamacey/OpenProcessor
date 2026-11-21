"""Every page, count and locate statement of the object list holds an index plan (15b P1, P4, P5).

The sorts table of 15b section 7 names the index of each sort (X1 to X5, X8, X28 to X32). A plan
here names an index and holds no sequential scan of ``item_state``; the same file runs at 10 million
rows with ``OP_CH2_SEED_PROJECT`` (INTERFACE section 10.8). Which index of the 0011 schema each plan
names is asserted by its columns in the plan text, not by a name the migration picks.
"""

from __future__ import annotations

import asyncio
import uuid

import psycopg
import pytest
from _item_read_support import (
    PlanSession,
    fill_item_summary,
    new_project,
    seed_items,
    seed_plan_world,
    seeded_project,
    sorted_rows,
)

from src.db.queries.item_filter import FilterScope, item_filter_sql, visibility_clauses
from src.db.queries.totals import count_items, estimate_matches
from src.db.repos.item_reads import locate_rows, object_sort, read_item_page
from src.db.session import async_session_factory
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import TOTAL_CAP, Total
from src.services.curation.crop_listing import crop_locate, crop_page
from src.services.curation.list_locate import ListLocation


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

EXTRA = visibility_clauses(include_test=False, include_excluded=False)
STATE_SORTS = [
    'updated_at:desc',
    'updated_at:asc',
    'created_at:desc',
    'crop_area_norm:asc',
    'crop_rank_in_image:desc',
    'confidence:asc',
    'confidence:desc',
    'detector_confidence:desc',
    'detector_class_name:asc',
]


@pytest.fixture(scope='module')
def plan_world(pg):
    seeded = seeded_project()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        if seeded is not None:
            yield conn, seeded
            return
        project = seed_plan_world(conn)
        # a detector scored nearly every object; the hundredth it did not is the walk's null segment
        conn.execute(
            'UPDATE item_state SET detector_confidence = random() '
            'WHERE project_id = %s AND item_key %% 100 <> 0',
            (project,),
        )
        conn.execute('VACUUM ANALYZE item_state')
        yield conn, project


@pytest.fixture
def plan_db(plan_world, pg_env):
    return plan_world


def _no_scan_of_the_item_table(plans: list[str]) -> None:
    for plan in plans:
        assert 'Seq Scan on item_state' not in plan, plan
        assert 'Seq Scan on items' not in plan, plan
        assert sorted_rows(plan) <= 61, plan
        assert 'Index' in plan, plan


NO_ITEM_STATE_INDEX = {
    'created_at:desc', 'crop_area_norm:asc', 'crop_rank_in_image:desc', 'confidence:asc',
    'confidence:desc', 'detector_class_name:asc', 'detector_confidence:desc',
}  # fmt: skip


@pytest.mark.parametrize(
    'sort_id',
    [
        pytest.param(
            s,
            marks=pytest.mark.xfail(
                strict=True,
                reason='FX-IX: the walk sorts item_state, which has no index in this sort order '
                '(plan 15b: X28-X30 on items, X8/X31/X32 on detections; '
                'ix_item_state_detector_confidence ends in item_key, the sort in crop_id)',
            ),
        )
        if s in NO_ITEM_STATE_INDEX
        else s
        for s in STATE_SORTS
    ],
)
def test_a_page_on_every_state_sort_uses_an_index(plan_db, sort_id: str) -> None:
    conn, project = plan_db
    session = PlanSession(conn)
    asyncio.run(
        read_item_page(
            session, project, ItemFilter(), FilterScope(), object_sort(sort_id),
            state=None, limit=60, total=Total.exact(500), extra=EXTRA,
        )
    )  # fmt: skip
    _no_scan_of_the_item_table(session.plans)


def test_a_class_filter_reads_each_branch_on_the_class_index(plan_db) -> None:
    conn, project = plan_db
    session = PlanSession(conn)
    asyncio.run(
        read_item_page(
            session, project, ItemFilter(class_names=['x']), FilterScope(class_family=(1, 2)),
            object_sort('updated_at:desc'), state=None, limit=60, total=Total.exact(500), extra=EXTRA,
        )
    )  # fmt: skip
    plan = session.plans[0]
    _no_scan_of_the_item_table([plan])
    assert plan.count('Index Scan') + plan.count('Index Only Scan') >= 4, plan
    assert 'class_id' in plan


@pytest.mark.xfail(
    strict=True,
    reason='FX-IX: the sort-path read of a label_source filter is a Seq Scan on item_state '
    '(no index carries label_source; plan 15b section 7 budgets it at T_SORT rows)',
)
def test_a_guarded_page_and_a_capped_count_use_an_index(plan_db) -> None:
    conn, project = plan_db
    session = PlanSession(conn)
    asyncio.run(
        read_item_page(
            session, project, ItemFilter(label_source='human'), FilterScope(),
            object_sort('updated_at:desc'), state=None, limit=60,
            total=Total(TOTAL_CAP, capped=True), extra=EXTRA,
        )
    )  # fmt: skip
    _no_scan_of_the_item_table(session.plans)


@pytest.mark.parametrize(
    ('offset', 'before'),
    [(0, Total(0)), (50_000, Total(TOTAL_CAP, capped=True))],
    ids=['head', 'deep'],
)
def test_locate_reads_the_item_by_its_unique_key_and_the_rank_on_the_sort_index(
    plan_db, offset: int, before: Total
) -> None:
    """The rank count walks ``ix_item_state_updated`` from the item toward the head and stops at the
    cap: for the head item it reads nothing, for one deep in the list it reads ``TOTAL_CAP + 1``
    entries (an unordered count planned a Seq Scan, the row comparison being estimated at half the
    table)."""
    conn, project = plan_db
    crop = conn.execute(
        'SELECT crop_id FROM item_state WHERE project_id = %s ORDER BY updated_at DESC, crop_id DESC '
        'OFFSET %s LIMIT 1',
        (project, offset),
    ).fetchone()[0]
    session = PlanSession(conn)
    found = asyncio.run(
        locate_rows(
            session, project, ItemFilter(), FilterScope(), object_sort('updated_at:desc'), crop,
            extra=EXTRA,
        )
    )  # fmt: skip
    assert found.own is not None
    assert found.before == before
    _no_scan_of_the_item_table(session.plans[1:])
    rank_plan = session.plans[2]
    assert 'Index Scan Backward using ix_item_state_updated' in rank_plan, rank_plan


def test_the_planner_estimate_of_a_filter_is_near_its_actual_count(plan_db) -> None:
    """15b section 7 step 3: the estimate decides the path only when far from ``T_SORT``, so it
    must be of the right size (here: within a factor of three of the count) for every filter shape
    a first page meets, and planning must not execute the filter."""
    conn, project = plan_db
    session = PlanSession(conn)
    scope = FilterScope(class_family=(1, 2))
    filters = [
        ItemFilter(),
        ItemFilter(class_names=['x']),
        ItemFilter(label_source='human'),
        ItemFilter(label_validated=True),
    ]

    async def run():
        out = []
        for f in filters:
            where = item_filter_sql(f, scope, extra=EXTRA)
            estimate = await estimate_matches(session, project, where)
            # the count is the truth the estimate is held to, not a measured statement: no budget
            actual = await count_items(session, project, where, cap=10**9, budget_ms=120_000)
            out.append((f, estimate, actual.n))
        return out

    for f, estimate, actual in asyncio.run(run()):
        assert estimate is not None, f
        assert actual / 3 <= estimate + 1, (f, estimate, actual)
        assert estimate <= 3 * actual + 3, (f, estimate, actual)


# --- behaviour against rows (pending wave run) -----------------------------------------------


async def _walk(project, sort_id: str, *, limit: int = 97, **kw) -> list[str]:
    """Every crop id of the list in page order, following ``next_cursor`` to the end."""
    seen: list[str] = []
    cursor = None
    async with async_session_factory()() as session:
        while True:
            page = await crop_page(
                session, project, ItemFilter(**kw), sort_id=sort_id, include_test=False,
                include_excluded=False, cursor=cursor, limit=limit,
            )  # fmt: skip
            seen += [r.crop_id.hex for r in page.records]
            cursor = page.next_cursor
            if cursor is None:
                return seen


@pytest.fixture
def small_project(pg_env):
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project)
        yield conn, project


@pytest.mark.parametrize(
    'sort_id',
    ['updated_at:desc', 'updated_at:asc', 'created_at:desc', 'crop_area_norm:asc',
     'confidence:asc', 'confidence:desc', 'validated:desc', 'class_name:asc'],
)  # fmt: skip
def test_a_walk_reads_every_row_once_in_both_segments(small_project, sort_id: str) -> None:
    conn, project = small_project
    total = conn.execute(
        'SELECT count(*) FROM item_state WHERE project_id = %s AND NOT holdout AND NOT excluded',
        (project,),
    ).fetchone()[0]
    seen = asyncio.run(_walk(project, sort_id))
    assert len(seen) == len(set(seen)) == total


def test_missing_values_come_last_in_both_directions(small_project) -> None:
    conn, project = small_project
    for direction in ('asc', 'desc'):
        seen = asyncio.run(_walk(project, f'confidence:{direction}', limit=50))
        confidence = {
            r[0].hex: r[1]
            for r in conn.execute(
                'SELECT crop_id, class_confidence FROM item_state WHERE project_id = %s', (project,)
            )
        }
        values = [confidence[c] for c in seen]
        first_missing = next(i for i, v in enumerate(values) if v is None)
        assert all(v is None for v in values[first_missing:])
        present = values[:first_missing]
        assert present == sorted(present, reverse=direction == 'desc')


def test_a_count_over_ten_thousand_rows_is_capped_and_a_summary_is_exact(pg_env) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=10_001)

    async def first_page(f: ItemFilter):
        async with async_session_factory()() as session:
            return await crop_page(
                session, project, f, sort_id='updated_at:desc', include_test=False,
                include_excluded=False, cursor=None, limit=5,
            )  # fmt: skip

    # No filter is a summary key set: the total is the summary's, exact beyond the cap (15b section 5).
    assert asyncio.run(first_page(ItemFilter())).counts.total == Total(10_001)
    # ``max_rank`` reads the row, so the total is a count that stops at the cap.
    assert asyncio.run(first_page(ItemFilter(max_rank=1))).counts.total == Total(
        TOTAL_CAP, capped=True
    )


def test_locate_agrees_with_the_page_that_follows(small_project) -> None:
    _conn, project = small_project
    ordered = asyncio.run(_walk(project, 'confidence:desc', limit=40))
    target = ordered[123]

    async def where():
        async with async_session_factory()() as session:
            found = await crop_locate(
                session, project, ItemFilter(), sort_id='confidence:desc', include_test=False,
                include_excluded=False, crop_id=uuid.UUID(hex=target),
            )  # fmt: skip
            assert isinstance(found.where, ListLocation)
            page = await crop_page(
                session, project, ItemFilter(), sort_id='confidence:desc', include_test=False,
                include_excluded=False, cursor=found.where.cursor_before, limit=3,
            )  # fmt: skip
            return found.where.index, [r.crop_id.hex for r in page.records]

    index, first_three = asyncio.run(where())
    assert index == 123
    assert first_three[0] == target
    assert first_three == ordered[123:126]


def test_hidden_counts_follow_the_filter_and_leave_out_what_the_page_shows(small_project) -> None:
    conn, project = small_project
    for flag, offset in (('holdout', 0), ('excluded', 300)):
        conn.execute(
            f'UPDATE item_state SET {flag} = true WHERE item_key IN (SELECT item_key FROM '
            'item_state WHERE project_id = %s ORDER BY item_key LIMIT 300 OFFSET %s)',
            (project, offset),
        )
    fill_item_summary(conn, project)

    async def first(**kw):
        async with async_session_factory()() as session:
            return await crop_page(
                session,
                project,
                ItemFilter(),
                sort_id='updated_at:desc',
                cursor=None,
                limit=5,
                **kw,
            )

    hidden = asyncio.run(first(include_test=False, include_excluded=False)).counts.hidden
    assert (hidden.test_holdout, hidden.excluded) == (300, 300)
    shown = asyncio.run(first(include_test=True, include_excluded=False)).counts.hidden
    assert (shown.test_holdout, shown.excluded) == (0, 300)

"""Plans of the review queue's statements and of the counts read from the summaries (15a section
2.6, 15b P3, P8): the index each reads and no sequential scan of ``item_state``. Run by the gate on
the chapter's seed; here the table is small, so ``enable_seqscan`` is off to show which index a
statement can use."""

from __future__ import annotations

import re
import secrets
import types
import uuid
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.queries.item_filter import FilterSql
from src.db.queries.item_filter.review import tab_sql
from src.db.queries.item_filter.scope import Binder
from src.db.repos import class_counts, review_counts, selection_reads
from src.domain import review_tabs


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

ROWS = 20000
PAGE = 31


class _Scalar:
    def __iter__(self) -> Any:
        return iter(())

    def scalar(self) -> bool:
        return False

    def scalar_one(self) -> int:
        return 0

    def one(self) -> Any:
        return types.SimpleNamespace(
            detections=0, images=0, locked=0, in_holdout=0, unlabeled=0, located=0,
            taken_from=None, taken_to=None,
        )  # fmt: skip


class _Recorder:
    """Stands in for the session: keeps the statements the repository functions send."""

    def __init__(self) -> None:
        self.statements: list[tuple[Any, Any]] = []

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self.statements.append((statement, params))
        return _Scalar()


def _explain(conn: Any, statement: Any, params: Any) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = conn.execute('EXPLAIN ' + str(compiled), {**compiled.params, **(params or {})})
    return '\n'.join(r[0] for r in plan.fetchall())


@pytest.fixture
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'plan-{uuid.uuid4().hex[:8]}')
        # item_key is global: each seeding takes its own block of keys
        # foreign keys are off for this seeding connection only
        conn.execute('SET session_replication_role = replica')
        conn.execute(
            'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
            'geometry_source, geometry_revision, class_id, class_confidence, class_validated, '
            'region_revision, created_at, updated_at) '
            "SELECT %s + n, %s, n, gen_random_uuid(), '{0,0,1,1}', 1, 1, 'detector', 1, "
            'CASE WHEN n %% 10 = 0 THEN NULL ELSE n %% 50 END, (n %% 100) / 100.0, n %% 7 = 0, 1, '
            "now(), now() - n * interval '1 second' FROM generate_series(1, %s) AS n",
            (secrets.randbelow(10**6) * ROWS + 9_000_000, project, ROWS),
        )
        conn.execute('ANALYZE')
        conn.execute('SET enable_seqscan = off')
        yield conn, project


def _page_plan(conn: Any, project: uuid.UUID, tab: str, order: str) -> str:
    from sqlalchemy import text

    predicate = tab_sql(tab, Binder())
    statement = text(
        f'SELECT s.item_key, s.crop_id FROM item_state s WHERE s.project_id = :project AND '
        f'{predicate} ORDER BY {order} LIMIT {PAGE}'
    )
    return _explain(conn, statement, {'project': project})


@pytest.mark.parametrize('tab', ['check_machine'])
async def test_a_tab_page_on_the_confidence_sort_reads_x4_and_no_sequential_scan(
    planner, tab: str
) -> None:
    conn, project = planner
    plan = _page_plan(conn, project, tab, 's.class_confidence ASC, s.crop_id ASC')
    assert 'ix_item_state_review_confidence' in plan, plan
    assert 'Seq Scan' not in plan, plan


async def test_the_review_default_literal_lets_the_partial_index_prove_its_predicate(
    planner,
) -> None:
    conn, project = planner
    plan = _page_plan(conn, project, 'to_label', 's.class_confidence ASC, s.crop_id ASC')
    assert 'ix_item_state_review_confidence' in plan, plan


async def test_a_counted_tab_total_reads_the_review_summary_by_its_primary_key(planner) -> None:
    conn, project = planner
    recorder = _Recorder()
    tabs = list(review_tabs.TALLIED_TABS)
    await review_counts.tab_totals(cast('AsyncSession', recorder), project, tabs, include_test=True)
    [(statement, params)] = recorder.statements
    plan = _explain(conn, statement, params)
    assert 'pk_sum_review' in plan, plan
    assert 'pk_sum_deltas' in plan or 'sum_deltas' in plan, plan
    assert 'item_state' not in plan, plan


async def test_the_class_counts_read_the_item_summary_and_never_item_state(planner) -> None:
    conn, project = planner
    recorder = _Recorder()
    await class_counts.class_count_rows(cast('AsyncSession', recorder), project)
    [(statement, params)] = recorder.statements
    plan = _explain(conn, statement, params)
    assert 'pk_sum_items' in plan, plan
    assert 'item_state' not in plan, plan


async def test_the_to_label_default_sort_reads_the_detector_confidence_index(planner) -> None:
    """Needs ``ix_item_state_detector_confidence`` of migration 0014 (lane S3): red until S3 is merged."""
    conn, project = planner
    plan = _page_plan(conn, project, 'to_label', 's.detector_confidence DESC, s.item_key DESC')
    assert 'ix_item_state_detector_confidence' in plan, plan
    assert 'Seq Scan' not in plan, plan


async def test_the_scores_exist_probe_reads_the_scores_by_project(planner) -> None:
    conn, project = planner
    recorder = _Recorder()
    await review_counts.has_item_scores(cast('AsyncSession', recorder), project, 'mistakenness')
    [(statement, params)] = recorder.statements
    plan = _explain(conn, statement, params)
    assert 'Seq Scan' not in plan, plan


def _where() -> FilterSql:
    return FilterSql('s.class_id IS NULL', {})


async def test_a_selection_id_read_is_bounded_by_the_count_guard_and_uses_the_project_index(
    planner,
) -> None:
    conn, project = planner
    recorder = _Recorder()
    await selection_reads.selection_crop_ids(
        cast('AsyncSession', recorder), project, _where(), limit=20000
    )
    [(statement, params)] = recorder.statements
    plan = _explain(conn, statement, params)
    assert 'Seq Scan' not in plan, plan
    assert 'LIMIT' in str(statement) or 'Limit' in plan, plan


async def test_the_selection_aggregates_read_item_state_by_project_and_photos_by_key(
    planner,
) -> None:
    conn, project = planner
    recorder = _Recorder()
    await selection_reads.selection_aggregates(cast('AsyncSession', recorder), project, _where())
    [(statement, params)] = recorder.statements
    plan = _explain(conn, statement, params)
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'photo_capture' in plan, plan


async def test_the_selection_class_counts_join_the_registry_by_its_key(planner) -> None:
    conn, project = planner
    recorder = _Recorder()
    await selection_reads.selection_class_counts(
        cast('AsyncSession', recorder), project, _where(), top=10
    )
    [(statement, params)] = recorder.statements
    plan = _explain(conn, statement, params)
    assert 'Seq Scan on item_state' not in plan, plan


async def test_the_selection_cluster_count_reads_the_memberships_by_partition_and_item(
    planner,
) -> None:
    conn, project = planner
    recorder = _Recorder()
    await selection_reads.selection_cluster_count(
        cast('AsyncSession', recorder), project, _where(), partition_id=uuid.uuid4()
    )
    [(statement, params)] = recorder.statements
    plan = _explain(conn, statement, params)
    # the memberships by partition, from the covering index that also carries cluster_uid (the
    # primary key does not, and the count reads it); each member's item by the item_state key
    assert re.search(
        r'Index (Only )?Scan using \w*cluster_memberships\w* on cluster_memberships', plan
    ), plan
    assert 'Index Cond: (partition_id' in plan, plan
    assert 'pk_item_state' in plan, plan
    assert 'Seq Scan on cluster_memberships' not in plan, plan


async def test_the_proposals_of_a_term_read_the_partial_proposal_index_and_stop_at_the_limit(
    planner,
) -> None:
    conn, project = planner
    # the index is partial: only the few open proposals are in it, the other opinions are many
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
        'proposed_class) SELECT item_key, project_id, %s, 1, %s, %s FROM item_state '
        'WHERE project_id = %s AND item_key %% 100 = 0',
        ('vlm', 'new_class_pending', 'sidecar', project),
    )
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome) '
        'SELECT item_key, project_id, %s, 1, %s FROM item_state WHERE project_id = %s',
        ('classifier', 'matched', project),
    )
    conn.execute('ANALYZE class_opinions')
    recorder = _Recorder()
    await selection_reads.proposal_crop_ids(
        cast('AsyncSession', recorder), project, _where(), 'sidecar', limit=5001
    )
    [(statement, params)] = recorder.statements
    plan = _explain(conn, statement, params)
    assert 'ix_class_opinions_proposed' in plan, plan
    assert 'Seq Scan on class_opinions' not in plan, plan
    assert 'Limit' in plan, plan

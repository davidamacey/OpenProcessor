"""Plans of the cluster screens' reads of the serving partition (pending the wave run: needs PostgreSQL 18).

A cluster's members are read by X22 ``ix_cluster_memberships_cluster`` and the cluster-fit sorts by
X23 ``ix_cluster_memberships_score`` (15a section 2.6, 15b P8); neither holds a sequential scan of
``cluster_memberships``. The partition is seeded at 60,000 members in 300 clusters, with an
``item_state`` row for each, and analysed; the planner is left at its defaults, so a sequential
scan shows when an index is not used.
"""

from __future__ import annotations

import asyncio
import re
import secrets
import uuid
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import photos_only
from _research_seed import make_partition, make_project, primary_field
from sqlalchemy.dialects import postgresql

from src.db.queries.item_filter import FilterScope, visibility_clauses
from src.db.repos import cluster_card_reads as reads
from src.db.repos.item_reads import object_sort, read_item_page
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


pytestmark = pytest.mark.db

MEMBERS = 60_000
CLUSTERS = 300


@pytest.fixture(scope='module')
def seeded(pg):
    """``(connection, partition id, one cluster uid, project id)`` of an analysed, served
    partition of its own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'plan-{uuid.uuid4().hex[:8]}')
        partition = make_partition(conn, project)
        # item_key is global: this seeding takes its own block of keys. Foreign keys are off for
        # this seeding connection only.
        first = secrets.randbelow(10**6) * MEMBERS + 9_000_000
        conn.execute('SET session_replication_role = replica')
        # a card's representative reads its photo (the content cache key of its url): the members' photos exist
        photos_only(conn, project, MEMBERS)
        conn.execute(
            'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
            'geometry_source, geometry_revision, region_revision, created_at, updated_at) '
            "SELECT %s + g.n, %s, g.photo_key, gen_random_uuid(), '{0,0,1,1}', 1, 1, 'detector', 1, 1, "
            'now(), now() FROM (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS n '
            'FROM photos WHERE project_id = %s) g',
            (first, project, project),
        )
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
            'state, score) '
            'SELECT %s, %s, %s + g, md5((g %% %s)::text)::uuid, %s, (g %% 1000) / 1000.0 '
            'FROM generate_series(1, %s) g',
            (partition, project, first, CLUSTERS, 'assigned', MEMBERS),
        )
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
            "serving_partition_id, updated_by) VALUES (%s, 'item', 'class', %s, %s, 'test')",
            (project, primary_field(conn, project), partition),
        )
        conn.execute(
            'INSERT INTO sum_cluster_card (partition_id, project_id, cluster_uid, n_all, n_live, '
            'labelled_live, validated_live, conf_sum_live, conf_n_live, needs_review, review_n, '
            'top_class_ids, top_class_n, top_det, dup_groups) SELECT %s, %s, cluster_uid, count(*), '
            "count(*), 0, 0, 0, 0, 0, '{}', '{}', '{}', '', 0 FROM cluster_memberships "
            'WHERE partition_id = %s GROUP BY cluster_uid',
            (partition, project, partition),
        )
        conn.execute('ANALYZE photos')
        conn.execute('ANALYZE sum_cluster_card')
        conn.execute('ANALYZE item_state')
        conn.execute('ANALYZE cluster_memberships')
        row = conn.execute(
            'SELECT cluster_uid FROM cluster_memberships WHERE partition_id = %s LIMIT 1',
            (partition,),
        ).fetchone()
        assert row is not None
        yield conn, partition, row[0], project


def explain(conn: Any, sql: str, params: dict[str, Any]) -> str:
    plan = app_explain(conn, 'EXPLAIN ' + sql, params)
    return '\n'.join(r[0] for r in plan.fetchall())


class _Recorder:
    """Stands in for the session: keeps the statement the repository function sends."""

    def __init__(self) -> None:
        self.statements: list[tuple[Any, Any]] = []

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self.statements.append((statement, params))
        return []


def _page_plan(conn: Any, project: uuid.UUID, f: ItemFilter, sort_id: str) -> str:
    """The plan of the page statement ``read_item_page`` sends for ``f`` in ``sort_id`` order."""
    recorder = _Recorder()
    asyncio.run(
        read_item_page(
            cast('AsyncSession', recorder),
            project,
            f,
            FilterScope(project_id=project),
            object_sort(sort_id),
            state=None,
            limit=50,
            total=Total.exact(MEMBERS),
            extra=visibility_clauses(include_test=False, include_excluded=False),
        )
    )
    [(statement, params)] = recorder.statements
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    return explain(conn, str(compiled), {**compiled.params, **(params or {})})


def test_a_clusters_members_are_read_by_the_member_index_in_score_order(seeded) -> None:
    conn, partition, uid, _project = seeded
    plan = explain(
        conn,
        'SELECT subject_key, score FROM cluster_memberships '
        'WHERE partition_id = %(p)s AND cluster_uid = %(u)s '
        'ORDER BY score DESC NULLS LAST, subject_key DESC LIMIT 51',
        {'p': partition, 'u': uid},
    )
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'Seq Scan' not in plan, plan
    assert 'Sort' not in plan, plan


def test_the_cluster_fit_sort_walks_the_score_index(seeded) -> None:
    conn, partition, _uid, _project = seeded
    plan = explain(
        conn,
        'SELECT subject_key, score FROM cluster_memberships '
        'WHERE partition_id = %(p)s AND score IS NOT NULL '
        'ORDER BY score, subject_key LIMIT 51',
        {'p': partition},
    )
    assert 'ix_cluster_memberships_score' in plan, plan
    assert 'Seq Scan' not in plan, plan
    assert 'Sort' not in plan, plan


def test_the_cluster_filter_probes_the_member_index_for_the_named_clusters(seeded) -> None:
    conn, partition, uid, _project = seeded
    plan = explain(
        conn,
        'SELECT m.subject_key FROM cluster_memberships m '
        'WHERE m.partition_id = %(p)s AND m.cluster_uid = ANY(%(u)s::uuid[])',
        {'p': partition, 'u': [str(uid)]},
    )
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'Seq Scan' not in plan, plan


@pytest.mark.parametrize('direction', ['asc', 'desc'])
def test_the_object_list_on_the_cluster_fit_sort_walks_the_score_index(seeded, direction) -> None:
    """The page ``GET /crops?sort=cluster_score:<dir>`` reads (P8): X23 gives the order, so no
    sort node and no sequential scan of either table."""
    conn, _partition, _uid, project = seeded
    plan = _page_plan(conn, project, ItemFilter(), f'cluster_score:{direction}')
    assert 'ix_cluster_memberships_score' in plan, plan
    assert 'Seq Scan' not in plan, plan
    assert 'Sort' not in plan, plan


def test_core_first_reads_a_clusters_members_without_a_sequential_scan(seeded) -> None:
    """``order=core_first``: the cluster filter and the cluster-fit sort together, one page."""
    conn, _partition, uid, project = seeded
    plan = _page_plan(conn, project, ItemFilter(cluster_uids=[uid]), 'cluster_score:desc')
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'Seq Scan' not in plan, plan


def _psycopg_style(statement: Any) -> str:
    """A SQLAlchemy ``text`` statement with ``:name`` placeholders as ``%(name)s``."""
    return re.sub(r'(?<![:\w]):([a-z_][a-z_0-9]*)', r'%(\1)s', str(statement))


def _card_params(partition: uuid.UUID, project: uuid.UUID, uid: uuid.UUID | None) -> dict[str, Any]:
    return {'p': project, 'part': partition, 'cap': 1000, 'only': uid}


def test_the_card_page_reads_the_card_rows_of_the_partition_by_its_primary_key(seeded) -> None:
    """P7: the card page reads the partition's card rows (one per cluster) and the pending deltas,
    never the 60,000 member rows; one cluster is asked by the card's primary key. The card and delta
    tables are small here, so only the member tables are asserted free of a sequential scan."""
    conn, partition, uid, project = seeded
    for only in (uid, None):
        plan = explain(
            conn, _psycopg_style(reads._CARD_ROWS), _card_params(partition, project, only)
        )
        assert 'sum_cluster_card' in plan, plan
        assert 'cluster_memberships' not in plan, plan
        assert 'item_state' not in plan, plan


def test_the_representatives_read_each_clusters_members_on_the_member_index(seeded) -> None:
    """Row 12: a ``LATERAL`` per cluster of the page, each a short walk of X22 in score order."""
    conn, partition, uid, project = seeded
    plan = explain(
        conn,
        _psycopg_style(reads._REPRESENTATIVES),
        {'p': project, 'part': partition, 'uids': [str(uid)], 'per': 4},
    )
    assert 'ix_cluster_memberships_cluster' in plan, plan
    assert 'Seq Scan on cluster_memberships' not in plan, plan


@pytest.mark.parametrize('after', [None, [7, uuid.UUID(int=1)]])
def test_the_representatives_cluster_page_reads_card_rows_only_by_keyset(seeded, after) -> None:
    """SQF3a: the page of the representatives route is a keyset over the partition's card rows
    (live size desc, cluster asc), never ``OFFSET`` and never the member rows. No index is added
    here: the card table is one row per cluster (the index question waits for M1)."""
    conn, partition, _uid, _project = seeded
    recorder = _Recorder()
    asyncio.run(
        reads.cluster_page(
            cast('AsyncSession', recorder), partition, class_id=5, after=after, limit=201
        )
    )
    [(statement, params)] = recorder.statements
    sql = str(statement)
    assert 'OFFSET' not in sql.upper()
    plan = explain(conn, _psycopg_style(statement), params)
    assert 'sum_cluster_card' in plan, plan
    assert 'Seq Scan on cluster_memberships' not in plan, plan

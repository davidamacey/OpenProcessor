"""Plans and times of ``GET /regions/clusters`` at 100,000 boxes (lane S6c; pending the wave run:
needs PostgreSQL 18; plan 15b row 41).

A region-box partition of 100,000 members in 300 clusters, one accepted box per item, analysed, with
nine earlier runs of the same boxes stored beside it (a million memberships; the planner is left at
its defaults). The card aggregate reads every membership of the served partition (a box partition
has no summary table): it reads them through the membership indexes, never by a sequential scan of
``cluster_memberships`` (which would read the nine other runs too). With only two earlier runs the
partition is a third of the table and the planner rightly scans it all: the test holds the shape of
a store that keeps its run history. The measured times are logged (``-rP --log-level=INFO``) for the
wave's gate table.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import seed_items
from _research_seed import make_partition, primary_field
from _vector_world import _seed_boxes, new_project

from src.db.repos import region_cluster_reads as reads


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]

log = logging.getLogger(__name__)

BOXES = 100_000
CLUSTERS = 300
HISTORY = 9
GOOD = ['proposed', 'accepted']


@pytest.fixture
def served(pg: PgDatabase):
    """``(connection, partition id, project id, cluster uids)``: 100,000 boxes placed in 300
    clusters of a served region-box partition, analysed."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = new_project()
        seed_items(conn, project, BOXES)
        _seed_boxes(conn, project)
        conn.execute('SET session_replication_role = replica')
        # Earlier runs of the same boxes stay stored beside the served one: a scan of the whole table
        # is then a real cost, not the partition.
        for _ in range(HISTORY + 1):
            partition = make_partition(conn, project, target='region_box')
            conn.execute(
                'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, '
                'cluster_uid, state, score) SELECT %s, %s, box_key, md5((box_key %% %s)::text)::uuid, '
                "'assigned', (box_key %% 1000) / 1000.0 FROM box_state WHERE project_id = %s",
                (partition, project, CLUSTERS, project),
            )
            conn.execute(
                "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
                (partition,),
            )
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
            "serving_partition_id, updated_by) VALUES (%s, 'region_box', 'class', %s, %s, 'test')",
            (project, primary_field(conn, project, 'box'), partition),
        )
        for table in ('cluster_memberships', 'box_state', 'item_state'):
            conn.execute(f'ANALYZE {table}')
        uids = [
            r[0]
            for r in conn.execute(
                'SELECT DISTINCT cluster_uid FROM cluster_memberships WHERE partition_id = %s '
                'ORDER BY cluster_uid LIMIT 10',
                (partition,),
            ).fetchall()
        ]
        assert len(uids) == 10
        yield conn, partition, project, uids


def _psycopg_style(statement: Any) -> str:
    """A SQLAlchemy ``text`` statement with ``:name`` placeholders as ``%(name)s``."""
    return re.sub(r'(?<![:\w]):([a-z_]+)', r'%(\1)s', str(statement))


def _params(partition: uuid.UUID, project: uuid.UUID, uids: list[Any]) -> dict[str, Any]:
    return {
        'p': project,
        'parts': [partition],
        'states': GOOD,
        'max_rank': None,
        'n': 50,
        'uids': [str(u) for u in uids],
        'per': 4,
    }


def _plan(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + _psycopg_style(statement), params).fetchall()
    return '\n'.join(r[0] for r in rows)


def _seconds(conn: Any, statement: Any, params: dict[str, Any]) -> float:
    started = time.perf_counter()
    conn.execute(_psycopg_style(statement), params).fetchall()
    return time.perf_counter() - started


def test_the_cards_member_reads_walk_the_membership_indexes_and_are_timed(served) -> None:
    """The three statements of the card list read the membership through its indexes, never by a
    sequential scan of ``cluster_memberships``; each representative read is a walk of X22. The warm
    times are logged for the wave's gate table, not asserted against a bar."""
    conn, partition, project, uids = served
    params = _params(partition, project, uids)
    for statement in (reads._CARDS, reads._TOPS, reads._REPRESENTATIVES):
        plan = _plan(conn, statement, params)
        assert 'Seq Scan on cluster_memberships' not in plan, plan
        assert any('Index' in ln and 'cluster_memberships' in ln for ln in plan.splitlines()), plan
    reps_plan = _plan(conn, reads._REPRESENTATIVES, params)
    assert 'ix_cluster_memberships_cluster' in reps_plan, reps_plan
    assert 'Seq Scan on box_state' not in reps_plan, reps_plan
    assert len(conn.execute(_psycopg_style(reads._CARDS), params).fetchall()) == 50
    for _ in range(2):  # the second run is the warm one
        cards = _seconds(conn, reads._CARDS, params)
        tops = _seconds(conn, reads._TOPS, params)
        reps = _seconds(conn, reads._REPRESENTATIVES, params)
    log.info(
        'GET /regions/clusters at %d boxes in %d clusters (warm): cards %.0f ms, tops %.0f ms, '
        'representatives of 10 clusters %.0f ms; total %.0f ms',
        BOXES,
        CLUSTERS,
        cards * 1000,
        tops * 1000,
        reps * 1000,
        (cards + tops + reps) * 1000,
    )

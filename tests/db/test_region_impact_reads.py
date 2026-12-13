"""The activation-impact reads and the region-stage gate count on PostgreSQL (pending the wave run:
needs PostgreSQL 18).

Five items carry region results written by different region-stage analysers; one more result is a
detector's (not a region stage's) and must not appear. The numbers the service builds from the
groups are ``tests/curation/test_region_impact.py``.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _item_read_support import PlanSession, new_project, seed_items
from _plan_seed import NEIGHBOUR_PHOTOS, detections_and_results, library, neighbour
from _research_seed import make_project
from _storage_seed import analyser
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text

from src.db.queries.item_filter import item_filter_sql
from src.db.repos.item_reads import resolve_scope
from src.db.repos.region_impact import ResultGroup, result_groups, validated_region_items
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter
from src.services.curation.region_stage_control import gate_skipped_items


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

# per item: (analyser (name, version), status, region_validated, gate_skip)
RESULTS: list[tuple[tuple[str, str], str, bool, str | None]] = [
    (('wheel', '2'), 'detected', False, None),
    (('wheel', '2'), 'detected', False, None),
    (('wheel', '1'), 'detection_failed', False, 'tier3_hit_rate'),
    (('region', '0'), 'pending_detection', False, None),
    (('wheel', '2'), 'detected', True, 'tier3_hit_rate'),
]


@pytest.fixture
def world(pg_env: Any) -> tuple[uuid.UUID, int]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=len(RESULTS) + 1)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        for key, ((name, version), status, validated, gate) in zip(keys, RESULTS, strict=False):
            conn.execute(
                'UPDATE item_state SET region_validated = %s WHERE item_key = %s', (validated, key)
            )
            conn.execute(
                'INSERT INTO item_region_results (item_key, project_id, analyser_id, status, '
                'gate_skip) VALUES (%s, %s, %s, %s, %s)',
                (key, project, analyser(conn, 'region_stage', name, version), status, gate),
            )
        # the sixth item: a detector's result row, not a region stage's
        conn.execute(
            'INSERT INTO item_region_results (item_key, project_id, analyser_id, status) '
            'VALUES (%s, %s, %s, %s)',
            (keys[-1], project, analyser(conn), 'detected'),
        )
        conn.execute(
            'INSERT INTO sum_region (project_id, class_id, region_status, region_validated, '
            "region_verifier, n) VALUES (%s, 1, 'detected', true, 'human', 3)",
            (project,),
        )
    return project, len(RESULTS)


@pytest.mark.asyncio
async def test_the_results_group_by_region_stage_analyser_status_and_validation(
    world: tuple[uuid.UUID, int],
) -> None:
    project, _n = world

    async with async_session_factory()() as session, project_tx(session, project):
        groups = await result_groups(session, project)

    assert sorted(groups) == sorted(
        [
            ResultGroup('wheel', '2', 'detected', False, 2),
            ResultGroup('wheel', '1', 'detection_failed', False, 1),
            ResultGroup('region', '0', 'pending_detection', False, 1),
            ResultGroup('wheel', '2', 'detected', True, 1),
        ]
    )


@pytest.mark.asyncio
async def test_the_validated_count_reads_the_region_summary(world: tuple[uuid.UUID, int]) -> None:
    project, _n = world

    async with async_session_factory()() as session, project_tx(session, project):
        assert await validated_region_items(session, project) == 3


@pytest.mark.asyncio
async def test_the_gate_skipped_count_is_the_results_with_a_gate_skip(
    world: tuple[uuid.UUID, int],
) -> None:
    project, _n = world

    async with async_session_factory()() as session:
        assert await gate_skipped_items(session, project) == 2


GATE_SKIPPED_EVERY = 500


def _seed_plan(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'imp-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    detections_and_results(conn, project, gate_skip_every=GATE_SKIPPED_EVERY)
    neighbour(conn, results=True, photos=NEIGHBOUR_PHOTOS)
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed_plan,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'detections',
        'item_region_results',
        'photo_capture',
    ),
)


@pytest.fixture(scope='module')
def plan_project(pg: Any) -> uuid.UUID:
    """A project at the size a library holds, one item in ``GATE_SKIPPED_EVERY`` skipped by the gate,
    another project's rows beside it; analysed, no planner option set. At a fortieth skipped (2.5k
    of 100k) the default cost model prefers a hash join that reads all of ``item_state`` over 2.5k
    random key probes; the gate skips a small share of a library, so the seed holds a share where
    probing by key is the cheaper plan."""
    return uuid.UUID(seed_handle(pg, PG_SEED)['project'])


@pytest.mark.asyncio
async def test_the_gate_skipped_count_reads_the_partial_index(
    pg: Any, plan_project: uuid.UUID
) -> None:
    """The count's predicate is the one ``ix_item_region_results_gate_skip`` holds (revision
    ``0016_gate_skip``); the plan is the one the project's size gets."""
    project = plan_project
    f = ItemFilter(region_gate_skipped=True)

    async with async_session_factory()() as session:
        where = item_filter_sql(f, await resolve_scope(session, project, f))
    statement = text(
        f'SELECT count(*) FROM item_state s WHERE s.project_id = :flt_project AND {where.where}'
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan_session = PlanSession(conn)
        await plan_session.execute(statement, {**where.params, 'flt_project': project})
    plan = '\n'.join(plan_session.plans)

    assert 'ix_item_region_results_gate_skip' in plan, plan
    assert 'Seq Scan on item_region_results' not in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan

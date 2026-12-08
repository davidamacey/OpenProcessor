"""A project that serves two embedding spaces answers the primary space's partition (lane S6c ruling 11;
pending the wave run: needs PostgreSQL 18).

``uq_cluster_activations_served_key`` is ``(project_id, target, level, embedding_field)``, so a project
may hold one activation per space, and the one refit last has the newest ``updated_at``. The three
serving probes (the item filter's ``SERVING_PARTITION``, the card read and the region read) name the
primary space's ``vector_field`` (the value ``cluster_run`` writes as ``embedding_field``) instead of
taking the newest row, so each is one row of the unique key with no sort and no limit.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import ensure_model_version, make_partition, make_project, make_space
from sqlalchemy import text

from src.db.queries.item_filter.cluster import SERVING_PARTITION
from src.db.repos import cluster_card_reads, region_cluster_reads
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]


class _Served:
    def __init__(self, project: uuid.UUID, item: uuid.UUID, other_item: uuid.UUID,
                 box: uuid.UUID, other_box: uuid.UUID) -> None:  # fmt: skip
        self.project = project
        self.item = item
        self.other_item = other_item
        self.box = box
        self.other_box = other_box


def _serve(conn: Any, project: uuid.UUID, target: str, field: str, minutes: int) -> uuid.UUID:
    part = make_partition(conn, project, status='ready', target=target)
    conn.execute(
        'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
        'serving_partition_id, updated_at, updated_by) '
        "VALUES (%s, %s, 'class', %s, %s, now() + make_interval(mins => %s), 'test')",
        (project, target, field, part, minutes),
    )
    return part


@pytest.fixture
def served(pg_env: Any) -> _Served:
    """Per target: the primary space's partition is the older activation, the optional space's the newer."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'sp-{uuid.uuid4().hex[:8]}')
        version = ensure_model_version(conn)
        make_space(conn, project, version, 'item_main', target='item', vector_field='f_main')
        make_space(
            conn,
            project,
            version,
            'item_side',
            target='item',
            role='optional',
            vector_field='f_side',
        )
        make_space(conn, project, version, 'box_main', target='box', vector_field='b_main')
        make_space(
            conn, project, version, 'box_side', target='box', role='optional', vector_field='b_side'
        )
        return _Served(
            project,
            _serve(conn, project, 'item', 'f_main', 0),
            _serve(conn, project, 'item', 'f_side', 5),
            _serve(conn, project, 'region_box', 'b_main', 0),
            _serve(conn, project, 'region_box', 'b_side', 5),
        )


def test_the_card_read_serves_the_primary_spaces_partition(served: _Served) -> None:
    async def run() -> Any:
        async with async_session_factory()() as session, project_tx(session, served.project):
            return await cluster_card_reads.serving(session, served.project)

    found = asyncio.run(run())
    assert found is not None
    assert found.partition_id == served.item


def test_the_item_filter_probe_serves_the_primary_spaces_partition(served: _Served) -> None:
    async def run() -> Any:
        async with async_session_factory()() as session, project_tx(session, served.project):
            result = await session.execute(
                text(f'SELECT {SERVING_PARTITION}'), {'flt_project': served.project}
            )
            return result.scalar_one()

    assert asyncio.run(run()) == served.item


def test_the_region_read_serves_the_primary_spaces_partition(served: _Served) -> None:
    async def run() -> list[uuid.UUID]:
        async with async_session_factory()() as session, project_tx(session, served.project):
            return await region_cluster_reads.serving_partitions(session, served.project)

    assert asyncio.run(run()) == [served.box]


def test_the_probes_are_one_row_of_the_unique_key_without_a_sort(
    pg_env: Any, served: _Served
) -> None:
    probes = {
        'item filter': (f'SELECT {SERVING_PARTITION}', {'flt_project': served.project}),
        'cards': (cluster_card_reads._SERVING, {'p': served.project}),
        'regions': (region_cluster_reads._SERVING, {'p': served.project}),
    }
    for name, (statement, params) in probes.items():
        sql = str(statement)
        assert 'ORDER BY' not in sql, name
        assert 'LIMIT' not in sql, name
        raw = sql.replace(':flt_project', '%(flt_project)s').replace(':p', '%(p)s')
        with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
            plan = '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + raw, params).fetchall())
        assert 'Sort' not in plan, f'{name}: {plan}'

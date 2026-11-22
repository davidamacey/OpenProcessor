"""The cluster screens' reads equal a hand count of the world's members (pending the wave run: needs
PostgreSQL 18). The world is the six items of ``_cluster_world``: cluster 0 holds a validated car, an
unlabelled car and an excluded truck; cluster 1 holds a holdout truck and a labelled truck."""

from __future__ import annotations

import uuid
from typing import Any

import _cluster_world as cw
import psycopg
import pytest
from _research_seed import make_project

from src.db.queries.item_filter import FilterSql
from src.db.repos import cluster_card_reads as reads, sum_compact
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


async def _served_world(pg_env: Any) -> cw.ClusterWorld:
    """The world with its pending partition filled, compacted and serving."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'cr-{uuid.uuid4().hex[:8]}')
        world = cw.seed_cluster_world(conn, project)
    await sum_compact.fill_partition(async_session_factory(), project, world.pending)
    await sum_compact.compact_all(async_session_factory(), project)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE cluster_activations SET serving_partition_id = %s, pending_partition_id = NULL '
            'WHERE project_id = %s',
            (world.pending, project),
        )
    return world


@pytest.mark.asyncio
async def test_the_card_rows_equal_the_hand_count_and_the_filtered_count(pg_env) -> None:
    world = await _served_world(pg_env)
    async with async_session_factory()() as session, project_tx(session, world.project):
        serving = await reads.serving(session, world.project)
        assert serving is not None
        assert serving.partition_id == world.pending
        assert serving.filling is False
        cards = await reads.card_rows(session, world.project, world.pending, cap=10)
        filtered = await reads.filtered_card_rows(
            session, world.project, world.pending, FilterSql('', {}), cap=10
        )
    by_uid = {c.cluster_uid: c for c in cards}
    for index, uid in enumerate(world.clusters):
        want = cw.expected_cluster(index)
        got = by_uid[uid]
        assert (got.n, got.labelled, got.validated) == (
            want['n_live'],
            want['labelled_live'],
            want['validated_live'],
        )
    # the card rows and the set-based count over the same members agree on every number
    assert {c.cluster_uid: (c.n, c.labelled, c.validated, c.detectors) for c in cards} == {
        c.cluster_uid: (c.n, c.labelled, c.validated, c.detectors) for c in filtered
    }
    assert by_uid[world.clusters[0]].detectors == {'car': 2}


@pytest.mark.asyncio
async def test_a_partition_being_filled_answers_filling(pg_env) -> None:
    world = await _served_world(pg_env)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE cluster_activations SET pending_partition_id = serving_partition_id '
            'WHERE project_id = %s',
            (world.project,),
        )
    async with async_session_factory()() as session, project_tx(session, world.project):
        serving = await reads.serving(session, world.project)
    assert serving is not None
    assert serving.filling is True


@pytest.mark.asyncio
async def test_the_facets_count_the_live_members_of_the_cluster_by_the_crops_predicates(
    pg_env,
) -> None:
    world = await _served_world(pg_env)
    async with async_session_factory()() as session, project_tx(session, world.project):
        facets = await reads.facet_rows(session, world.project, world.pending, world.clusters[0])
    # cluster 0: a validated car (0.9), an unlabelled car (0.7); the excluded truck is not counted
    assert (facets.total, facets.validated, facets.unvalidated) == (2, 1, 1)
    assert facets.detector_classes == [('car', 2)]
    assert facets.confidence_missing == 0
    assert sum(facets.confidence_bins) == 2
    assert facets.confidence_bins[9] == 1
    assert facets.confidence_bins[7] == 1
    # every tab is counted by the crops' own predicate: only the unlabelled car is left to review
    assert facets.review_tabs['all'] == 1
    assert all(n == 0 for tab, n in facets.review_tabs.items() if tab != 'all')


@pytest.mark.asyncio
async def test_the_representatives_are_the_best_scored_live_members(pg_env) -> None:
    world = await _served_world(pg_env)
    async with async_session_factory()() as session, project_tx(session, world.project):
        found = await reads.representatives(
            session, world.project, world.pending, world.clusters, per_cluster=5
        )
    assert len(found[world.clusters[0]]) == 2  # the excluded truck is not offered
    assert len(found[world.clusters[1]]) == 1  # the holdout truck is not offered
    assert all(r.score == pytest.approx(0.9) for rs in found.values() for r in rs)

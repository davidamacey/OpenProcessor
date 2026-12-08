"""``/clusters`` serves a run only in the space of the encoder the library searches with (pending the
wave run: needs PostgreSQL 18).

``serving_run`` matches the activation's ``embedding_field``: a project that holds one activation per
encoder (the same target and level, two vector fields) is served the run of the field it asks for, and a
field with no activation is served nothing, never the other encoder's run.
"""

from __future__ import annotations

import uuid

import _cluster_world as cw
import psycopg
import pytest
from _research_seed import add_cluster, make_identity, make_partition, make_project, primary_field

from src.db.repos import core_cluster_reads as reads
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

OTHER_FIELD = 'f_other_encoder'


def _world_with_two_encoders(pg_env) -> tuple[cw.ClusterWorld, str]:
    """The world serves ``serving`` in the primary field; a second activation serves ``pending`` in
    the field of another encoder."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'cc-{uuid.uuid4().hex[:8]}')
        world = cw.seed_cluster_world(conn, project)
        field = primary_field(conn, project)
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
            "serving_partition_id, updated_by) VALUES (%s, 'item', 'class', %s, %s, 'test')",
            (project, OTHER_FIELD, world.pending),
        )
    return world, field


@pytest.mark.asyncio
async def test_each_encoder_field_is_served_its_own_run(pg_env) -> None:
    world, field = _world_with_two_encoders(pg_env)
    async with async_session_factory()() as session, project_tx(session, world.project):
        mine = await reads.serving_run(session, world.project, field)
        other = await reads.serving_run(session, world.project, OTHER_FIELD)
    assert mine is not None
    assert other is not None
    assert (mine.partition_id, other.partition_id) == (world.serving, world.pending)
    assert other.n_clusters == 2


@pytest.mark.asyncio
async def test_a_field_with_no_activation_is_served_no_run(pg_env) -> None:
    world, _field = _world_with_two_encoders(pg_env)
    async with async_session_factory()() as session, project_tx(session, world.project):
        assert await reads.serving_run(session, world.project, 'f_third_encoder') is None


@pytest.mark.asyncio
async def test_another_projects_run_is_never_served(pg_env) -> None:
    world, field = _world_with_two_encoders(pg_env)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        stranger = make_project(conn, f'cc-{uuid.uuid4().hex[:8]}')
        primary_field(conn, stranger)
    async with async_session_factory()() as session, project_tx(session, stranger):
        assert await reads.serving_run(session, stranger, field) is None
    assert world.project != stranger


SCORES = (0.9, 0.9, 0.5, None, None)


def _members_world(pg_env) -> tuple[cw.ClusterWorld, uuid.UUID, uuid.UUID]:
    """Five visible items of class 1 in one cluster of a new run, scored ``SCORES``: ties, a lower
    score and two unscored."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'cm-{uuid.uuid4().hex[:8]}')
        world = cw.seed_cluster_world(conn, project)
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
            'SELECT DISTINCT photo_key, project_id, 1, now() FROM item_state WHERE project_id = %s',
            (project,),
        )
        keys = world.items[:5]
        conn.execute(
            'UPDATE item_state SET class_id = 1, excluded = false WHERE item_key = ANY(%s)', (keys,)
        )
        uid = make_identity(conn, project)
        run = make_partition(conn, project)
        add_cluster(conn, run, uid, 1)
        conn.cursor().executemany(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
            "state, score) VALUES (%s, %s, %s, %s, 'assigned', %s)",
            [(run, project, k, uid, sc) for k, sc in zip(keys, SCORES, strict=True)],
        )
    return world, run, uid


@pytest.mark.asyncio
async def test_a_cluster_is_walked_in_pages_of_two_with_scored_first_and_no_row_twice(
    pg_env,
) -> None:
    world, run, uid = _members_world(pg_env)
    keys = world.items[:5]
    expected = [keys[1], keys[0], keys[2], keys[4], keys[3]]
    seen: list[int] = []
    after: reads.MemberCursor | None = None
    async with async_session_factory()() as session, project_tx(session, world.project):
        for _ in range(6):  # a wrong cursor repeats a page; the bound keeps the test finite
            page = await reads.members_after(session, run, uid, [1], after, 2)
            seen += [m.item_key for m in page]
            if len(page) < 2:
                break
            after = (page[-1].score, page[-1].item_key)
    assert seen == expected

"""The region cluster cards equal a hand count of the serving region-box partition (lane S6c; pending
the wave run: needs PostgreSQL 18).

``search_world`` gives every item one accepted box. The test seeds a region-box partition over the
first eight items: cluster A holds the boxes of items 1 to 4 and a second box of item 1, and item 4
is a held-out item; cluster B holds the boxes of items 5 to 7, and item 7's box is rejected; item 8
sits in no cluster. So A counts 3 items and 4 boxes, B counts 2 items and 2 boxes.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _research_seed import add_cluster, make_identity, make_partition, primary_field

from src.db.repos import region_cluster_reads as reads
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]

GOOD = ('proposed', 'accepted')


def _seed(pg: PgDatabase, world: World) -> tuple[uuid.UUID, uuid.UUID]:
    """Returns the uids of clusters A and B."""
    project = world.project
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT item_key, box_key FROM box_state WHERE project_id = %s ORDER BY item_key LIMIT 8',
            (project,),
        ).fetchall()
        items = [r[0] for r in rows]
        boxes = [r[1] for r in rows]
        analyser = conn.execute(
            'SELECT analyser_id FROM region_boxes WHERE item_key = %s', (items[0],)
        ).fetchone()
        assert analyser is not None
        second = conn.execute(
            'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, state) '
            "VALUES (%s, %s, 'b2', %s, 2, '{0,0,1,1}', 'proposed') RETURNING box_key",
            (project, items[0], analyser[0]),
        ).fetchone()
        assert second is not None
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, box_key, bbox, state, ordinal) '
            "VALUES (%s, %s, 'b2', %s, '{0,0,1,1}', 'accepted', 1)",
            (project, items[0], second[0]),
        )
        conn.execute('UPDATE item_state SET holdout = true WHERE item_key = %s', (items[3],))
        conn.execute("UPDATE box_state SET state = 'rejected' WHERE box_key = %s", (boxes[6],))
        # the world validates every second item by key: start from none, then validate exactly one
        conn.execute(
            'UPDATE item_state SET class_validated = false WHERE project_id = %s', (project,)
        )
        conn.execute(
            'UPDATE item_state SET class_validated = true WHERE item_key = %s', (items[1],)
        )
        uid_a, uid_b = (make_identity(conn, project, 'region_box') for _ in range(2))
        part = make_partition(conn, project, target='region_box')
        add_cluster(conn, part, uid_a, 1)
        add_cluster(conn, part, uid_b, 2)
        placed = [
            (boxes[0], uid_a, 0.5),
            (second[0], uid_a, 0.9),
            (boxes[1], uid_a, 0.1),
            (boxes[2], uid_a, None),
            (boxes[3], uid_a, 0.7),
            (boxes[4], uid_b, 0.3),
            (boxes[5], uid_b, 0.4),
            (boxes[6], uid_b, 0.8),
        ]
        for key, uid, score in placed:
            conn.execute(
                'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, '
                "cluster_uid, state, score) VALUES (%s, %s, %s, %s, 'assigned', %s)",
                (part, project, key, uid, score),
            )
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
            "state) VALUES (%s, %s, %s, NULL, 'unassigned')",
            (part, project, boxes[7]),
        )
        conn.execute(
            "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
            (part,),
        )
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
            "serving_partition_id, updated_by) VALUES (%s, 'region_box', 'class', %s, %s, 'test')",
            (project, primary_field(conn, project, 'box'), part),
        )
    return uid_a, uid_b


def _read(world: World, **kw: Any) -> tuple[list[reads.RegionCard], dict[Any, list[Any]]]:
    async def run() -> tuple[list[reads.RegionCard], dict[Any, list[Any]]]:
        async with async_session_factory()() as session, project_tx(session, world.project):
            parts = await reads.serving_partitions(session, world.project)
            cards = await reads.region_cards(
                session, world.project, parts, states=GOOD, max_rank=None, max_clusters=10
            )
            reps = await reads.region_representatives(
                session,
                world.project,
                parts,
                [c.cluster_uid for c in cards],
                states=GOOD,
                max_rank=kw.get('max_rank'),
                per_cluster=3,
            )
            return cards, reps

    return asyncio.run(run())


def test_the_cards_count_items_and_boxes_of_the_live_good_members(
    pg: PgDatabase, search_world: World
) -> None:
    uid_a, uid_b = _seed(pg, search_world)
    cards, _reps = _read(search_world)
    got = {c.cluster_uid: (c.size, c.box_count, c.validated) for c in cards}
    assert got == {uid_a: (3, 4, 1), uid_b: (2, 2, 0)}
    assert [c.cluster_uid for c in cards] == [uid_a, uid_b]  # largest first


def test_the_representatives_are_the_best_scored_boxes_unscored_last(
    pg: PgDatabase, search_world: World
) -> None:
    uid_a, uid_b = _seed(pg, search_world)
    _cards, reps = _read(search_world)
    assert [box for _crop, box in reps[uid_a]] == ['b2', 'b1', 'b1']
    assert len(reps[uid_b]) == 2


def test_a_project_with_no_served_region_partition_has_no_cards(
    pg: PgDatabase, search_world: World
) -> None:
    cards, reps = _read(search_world)
    assert (cards, reps) == ([], {})

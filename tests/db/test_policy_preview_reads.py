"""The stored items an ingest-policy preview reads (lane S9e-ii; needs PostgreSQL), as the app role inside
``project_tx``: the rows of the project only, photos in key order and items in rank order, each with the
class it carries by name and its embedding state in the primary item space. Run by the wave.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project as new_project_row, seed_items

from src.db.repos.policy_preview_reads import preview_rows
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    import uuid

    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _rows(
    world: World, *, project: uuid.UUID | None = None, max_items: int = 10_000, space: bool = True
) -> list[Any]:
    async def run() -> list[Any]:
        who = project or world.project
        async with async_session_factory()() as session, project_tx(session, who):
            return await preview_rows(
                session,
                who,
                max_items=max_items,
                space_id=world.item_space.id if space else None,
                vector_table=world.item_space.vector_table if space else None,
            )

    return asyncio.run(run())


def test_rows_come_by_photo_then_rank_and_stop_at_the_cap(
    pg: PgDatabase, scratch_world: World
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # two more items on the first photo, ranks 2 and 3 (the seed gives one item per photo, rank 1)
        found = conn.execute(
            'SELECT photo_key FROM item_state WHERE project_id = %s ORDER BY photo_key LIMIT 1',
            (scratch_world.project,),
        ).fetchone()
        assert found is not None
        first = found[0]
        for rank in (3, 2):
            conn.execute(
                'INSERT INTO items (project_id, photo_key, crop_id) '
                'SELECT project_id, photo_key, gen_random_uuid() FROM photos WHERE photo_key = %s',
                (first,),
            )
            conn.execute(
                'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
                'geometry_source, geometry_revision, region_revision, created_at, updated_at) '
                "SELECT item_key, project_id, photo_key, crop_id, '{0,0,1,1}', %s, %s, 'detector', 0, 0, "
                'now(), now() FROM items WHERE photo_key = %s AND item_key NOT IN '
                '(SELECT item_key FROM item_state) ',
                (rank / 10, rank, first),
            )
    rows = _rows(scratch_world)
    assert [r.photo_key for r in rows[:3]] == [first] * 3
    assert [round(r.area, 1) for r in rows[:3]][1:] == [0.2, 0.3]  # rank order within the photo
    assert [r.photo_key for r in rows] == sorted(r.photo_key for r in rows)
    assert len(_rows(scratch_world, max_items=2)) == 2


def test_the_embedding_state_is_the_vector_the_gap_or_deferred(
    pg: PgDatabase, scratch_world: World
) -> None:
    project = scratch_world.project
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # the seed embeds every item but every fifth (item_key % 5 = 0)
        conn.execute(
            'INSERT INTO vector_gaps (space_id, project_id, subject_key, reason) '
            "SELECT %s, project_id, item_key, 'not_selected' FROM item_state "
            'WHERE project_id = %s AND item_key %% 10 = 0',
            (scratch_world.item_space.id, project),
        )
    by_key = {
        r.photo_key: r.embedding_state for r in _rows(scratch_world)
    }  # one item per photo: the photo stands for the item
    states = set(by_key.values())
    assert states == {'embedded', 'not_selected', 'deferred'}
    assert [r.embedding_state for r in _rows(scratch_world, space=False)][:3] == ['deferred'] * 3


def test_the_class_is_read_by_name_and_another_projects_rows_never_appear(
    pg: PgDatabase, scratch_world: World
) -> None:
    project = scratch_world.project
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        other = new_project_row(conn)
        seed_items(conn, other, 20)
        for who in (project, other):
            conn.execute(
                'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 5) '
                'ON CONFLICT DO NOTHING',
                (who,),
            )
            conn.execute(
                'INSERT INTO project_classes (project_id, class_id, name, name_key) '
                "VALUES (%s, 1, 'sedan', 'sedan')",
                (who,),
            )
        conn.execute("UPDATE item_state SET detector_class_name = 'car'")
    rows = _rows(scratch_world)
    assert len(rows) == 2000
    # the seed gives item_key % 5 as the class id: id 1 has a registry name, the others none
    assert {r.class_name for r in rows} == {'sedan', None}
    assert {r.detector_class_name for r in rows} == {'car'}
    assert len(_rows(scratch_world, project=other, space=False)) == 20

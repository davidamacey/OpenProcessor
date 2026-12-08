"""``rows_for_pairs`` and ``same_text_key`` over a seeded project (pending the wave run: needs
PostgreSQL 18): the rows of boxes a route picked itself come from the record, one read for all the
pairs, and only for this project's items; a box's text is read by its item's crop id. The row rules
are ``tests/curation/test_region_pairs.py``."""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _item_read_support import new_project, seed_items

from src.db.session import async_session_factory
from src.domain.wire_ids import to_wire
from src.services.curation.region_box_page import rows_for_pairs
from src.services.curation.region_text_search import same_text_key


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _crops(conn: psycopg.Connection[Any], project: uuid.UUID) -> list[uuid.UUID]:
    return [
        r[0]
        for r in conn.execute(
            'SELECT crop_id FROM items WHERE project_id = %s ORDER BY item_key', (project,)
        )
    ]


@pytest.mark.asyncio
async def test_the_pairs_of_a_project_are_rows_in_the_order_given(pg_env: Any) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=3)
        crops = _crops(conn, project)

    async with async_session_factory()() as session:
        rows = await rows_for_pairs(
            session,
            project,
            [(to_wire(crops[2]), 'b2', {'d': 1}), (to_wire(crops[0]), 'b1', {'d': 2})],
        )

    assert [(r['crop_id'], r['region_box_id'], r['d']) for r in rows] == [
        (to_wire(crops[2]), 'b2', 1),
        (to_wire(crops[0]), 'b1', 2),
    ]


@pytest.mark.asyncio
async def test_same_text_key_reads_the_box_text_of_this_project_only(pg_env: Any) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        mine, other = new_project(conn), new_project(conn)
        for project in (mine, other):
            seed_items(conn, project, rows=1)
            conn.execute(
                'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, detector, '
                "text, text_fold, ordinal) SELECT project_id, item_key, 'b1', "
                "'{0.1,0.1,0.2,0.3}'::real[], 'accepted', 0.5, 'det_a', 'ab-1', 'AB1', 0 "
                'FROM item_state WHERE project_id = %s',
                (project,),
            )
        mine_crop, foreign = _crops(conn, mine)[0], _crops(conn, other)[0]

    async with async_session_factory()() as session:
        assert await same_text_key(session, mine, f'{to_wire(mine_crop)}:b1') == 'AB1'
        with pytest.raises(LookupError):
            await same_text_key(session, mine, f'{to_wire(foreign)}:b1')
        with pytest.raises(LookupError):
            await same_text_key(session, mine, f'{to_wire(mine_crop)}:b2')


@pytest.mark.asyncio
async def test_an_item_of_another_project_yields_no_row(pg_env: Any) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        mine, other = new_project(conn), new_project(conn)
        seed_items(conn, mine, rows=1)
        seed_items(conn, other, rows=1)
        foreign = _crops(conn, other)[0]

    async with async_session_factory()() as session:
        rows = await rows_for_pairs(session, mine, [(to_wire(foreign), 'b1', {})])

    assert rows == []

"""The photos an export can split for each class, on a real database (pending the wave run).

An export cuts its splits by photo, and a photo holding any frozen test item goes to test whole.
``photos_per_class`` counts, per class, the distinct photos that hold a cohort item of the class
and no held-out item; the world below is built so each rule changes a number.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _item_read_support import new_project, seed_items

from src.db.repos.export_counts import photos_per_class
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ITEMS = 60


def _validated(conn: Any, project: uuid.UUID, class_id: int) -> list[tuple[int, int]]:
    return conn.execute(
        'SELECT item_key, photo_key FROM item_state WHERE project_id = %s AND class_id = %s '
        'AND class_validated ORDER BY item_key',
        (project, class_id),
    ).fetchall()


def _move_to_photo(conn: Any, item_key: int, photo_key: int) -> None:
    conn.execute('UPDATE items SET photo_key = %s WHERE item_key = %s', (photo_key, item_key))
    conn.execute('UPDATE item_state SET photo_key = %s WHERE item_key = %s', (photo_key, item_key))


@pytest.fixture
def world(pg: Any) -> tuple[uuid.UUID, dict[str, int]]:
    """The project and the photo counts the construction implies, by class (0 and 1)."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, ITEMS)
        zero, one = _validated(conn, project, 0), _validated(conn, project, 1)
        assert len(zero) >= 5, len(zero)
        assert len(one) >= 3, len(one)
        # two class-0 objects on one photo count once
        _move_to_photo(conn, zero[1][0], zero[0][1])
        # a held-out class-0 object takes its whole photo out of the count
        conn.execute('UPDATE item_state SET holdout = true WHERE item_key = %s', (zero[2][0],))
        # a class-1 object on the held-out photo is out with it, though it is not held out itself
        _move_to_photo(conn, one[0][0], zero[2][1])
        # a person set one class-0 object aside: not in the cohort
        conn.execute('UPDATE item_state SET excluded = true WHERE item_key = %s', (zero[4][0],))
        conn.execute('ANALYZE item_state')
    return project, {'zero': len(zero) - 1 - 1 - 1, 'one': len(one) - 1}


@pytest.mark.asyncio
async def test_a_class_counts_the_photos_an_export_can_split(
    world: tuple[uuid.UUID, dict[str, int]],
) -> None:
    project, expected = world
    async with async_session_factory()() as session, project_tx(session, project):
        found = await photos_per_class(session, project, [0, 1, 2, 99], excluded_detector_ids=())
    assert found[0] == expected['zero']
    assert found[1] == expected['one']
    assert found[99] == 0


@pytest.mark.asyncio
async def test_no_class_ids_read_nothing(world: tuple[uuid.UUID, dict[str, int]]) -> None:
    project, _ = world
    async with async_session_factory()() as session, project_tx(session, project):
        assert await photos_per_class(session, project, [], excluded_detector_ids=()) == {}

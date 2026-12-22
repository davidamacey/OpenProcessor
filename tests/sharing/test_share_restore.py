"""A share read after a restore, and after its undo, shows no more than just before it (database tier): the copy
is made, the library then keeps photos back, the restore's prepare carries that onto the copy, and the share is
read from the copy put in the library's place."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from _exclusion_worlds import _analyser, _face, _sql
from _share_world import BASE, Shared, album_scope, all_photos, make_share
from backup.test_restore_accounts import Pair
from backup.test_restore_shares import _used_owner

from src.services.sharing import views


pytestmark = pytest.mark.db


@pytest.fixture
def pg(pg_own: Any) -> Any:
    """A database of this test alone: it is copied and renamed."""
    return pg_own


@pytest.fixture
def pair(pg: Any) -> Iterator[Pair]:
    both = Pair(pg)
    try:
        yield both
    finally:
        both.drop()


def _server(pg: Any) -> Any:
    return psycopg.connect(pg.server.conninfo(), autocommit=True)


def _alone(conn: Any, name: str) -> None:
    conn.execute(
        'SELECT pg_terminate_backend(pid) FROM pg_stat_activity '
        'WHERE datname = %s AND pid <> pg_backend_pid()',
        (name,),
    )


def _switch(pg: Any, pair: Pair) -> None:
    """The restore's swap: the two databases trade names."""
    spare = f'{pair.live_name}_spare'
    with _server(pg) as conn:
        for old, new in (
            (pair.live_name, spare),
            (pair.restored_name, pair.live_name),
            (spare, pair.restored_name),
        ):
            _alone(conn, old)
            conn.execute(f'ALTER DATABASE "{old}" RENAME TO "{new}"')  # nosec B608


async def _served(shared: Shared) -> dict[str, list[float] | None]:
    """Every photo the share serves and where it says it was taken."""
    async with album_scope(shared) as scope:
        tiles = await all_photos(scope)
        return {
            tile.image_id: (await views.photo_detail(scope, tile.image_id, base=BASE)).position
            for tile in tiles
        }


@pytest.mark.asyncio
async def test_a_share_shows_no_more_after_a_restore_or_its_undo(
    pg: Any, pair: Pair, world: dict[str, Any], served_real: None
) -> None:
    project, keys = world['project'], world['keys']
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        shared = make_share(world, conn)
        _used_owner(conn)
    everything = await _served(shared)
    assert list(everything) == shared.ids([0, 1, 2, 3, 4, 5])
    assert all(everything.values())

    with _server(pg) as conn:
        _alone(conn, pair.live_name)
    pair.snapshot()  # what the dump holds

    # after the dump: a photo hidden, one trashed, one taken out, a person kept out, one moved by hand
    _sql(pg, 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', keys[0])
    _sql(pg, 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', keys[1])
    _sql(pg, 'DELETE FROM membership_state WHERE entity_key = %s AND subject_key = %s',
         shared.lib.album, keys[3])  # fmt: skip
    ((cleo,),) = _sql(
        pg,
        "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'person', %s) "
        'RETURNING entity_key',
        project,
        _analyser(pg, 'face_grouping'),
    )
    _face(pg, project, keys[4], _analyser(pg, 'face_detector'), cleo, 'confirmed')
    _sql(
        pg,
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
        "VALUES (%s, 'person', jsonb_build_object('entity_key', %s::bigint), 'block', 1)",
        project,
        cleo,
    )
    _sql(
        pg,
        "UPDATE photo_state SET lat = 41.1, lon = -8.6, location_source = 'user' WHERE photo_key = %s",
        keys[2],
    )
    before = await _served(shared)
    assert list(before) == shared.ids([2, 5])
    assert before[shared.ids([2])[0]] == [41.1, -8.6]

    carried = pair.carry()
    _switch(pg, pair)

    assert await _served(shared) == before

    # after the restore: one more kept back and locations dropped; the undo brings back the database from before it
    _sql(pg, 'UPDATE photo_state SET archived = true WHERE photo_key = %s', keys[5])
    _sql(
        pg,
        'INSERT INTO project_settings (project_id, location_policy, updated_by) '
        "VALUES (%s, 'drop', 'test') ON CONFLICT (project_id) DO UPDATE SET location_policy = 'drop'",
        project,
    )
    restored = await _served(shared)
    assert restored == {shared.ids([2])[0]: None}

    pair._carry(pair.live_name, pair.restored_name, carried.shares.since_the_dump)
    _switch(pg, pair)

    assert await _served(shared) == restored

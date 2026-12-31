"""A share read after a restore, and after its undo, shows no more than just before it (database tier): the copy
is made, the library then keeps photos back, the restore's prepare carries that onto the copy, and the share is
read from the copy put in the library's place."""

from __future__ import annotations

import asyncio
import contextvars
import uuid
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _exclusion_worlds import _analyser, _face, _sql
from _share_world import BASE, Shared, album_scope, all_photos, make_share
from backup.test_restore_accounts import Pair
from backup.test_restore_shares import _used_owner
from psycopg.types.json import Jsonb
from test_share_upload_reservations import (
    _body,
    _guest,
    _ingest,
    _refused,
    _stop_sharing,
    _upload_link,
)

from src.core.exceptions import RequestRejectedError
from src.db.repos.claim_rows import draft_row
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_builders_library_advanced import exclusion_released
from src.services.sharing import uploads, views


if TYPE_CHECKING:
    from src.domain.claims import ClaimDraft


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


def _claim(pg: Any, project: uuid.UUID, draft: ClaimDraft) -> int:
    row = draft_row(project, draft)
    columns = ', '.join(row)
    values = [Jsonb(v) if isinstance(v, dict) else v for v in row.values()]
    slots = ', '.join(['%s'] * len(values))
    statement = f'INSERT INTO claims ({columns}) VALUES ({slots}) RETURNING claim_id'  # nosec B608
    return _sql(pg, statement, *values)[0][0]


@pytest.mark.asyncio
async def test_an_erased_photo_and_an_undone_release_do_not_come_back_into_a_share(
    pg: Any, pair: Pair, world: dict[str, Any], served_real: None
) -> None:
    project, keys = world['project'], world['keys']
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        shared = make_share(world, conn)
        _used_owner(conn)

    # before the dump: a person is kept out, and one photo of theirs is released by hand
    ((cleo,),) = _sql(
        pg,
        "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'person', %s) "
        'RETURNING entity_key',
        project,
        _analyser(pg, 'face_grouping'),
    )
    _face(pg, project, keys[4], _analyser(pg, 'face_detector'), cleo, 'confirmed')
    ((rule_key, rule_id),) = _sql(
        pg,
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
        "VALUES (%s, 'person', jsonb_build_object('entity_key', %s::bigint), 'block', 1) "
        'RETURNING rule_key, rule_id',
        project,
        cleo,
    )
    _sql(
        pg,
        'INSERT INTO photo_exclusions (photo_key, rule_key, project_id, decision) '
        "VALUES (%s, %s, %s, 'released')",
        keys[4],
        rule_key,
        project,
    )
    release = _claim(pg, project, exclusion_released(keys[4], rule_id=rule_id, op_id=None))
    assert list(await _served(shared)) == shared.ids([0, 1, 2, 3, 4, 5])

    with _server(pg) as conn:
        _alone(conn, pair.live_name)
    pair.snapshot()  # what the dump holds

    # after the dump: the release undone, and a shared photo erased
    _sql(pg, 'DELETE FROM photo_exclusions WHERE photo_key = %s', keys[4])
    _claim(pg, project, withdraw_claim(release, op_id=None))
    _sql(
        pg,
        "DELETE FROM membership_state WHERE subject_kind = 'photo' AND subject_key = %s",
        keys[0],
    )
    _sql(pg, 'DELETE FROM photos WHERE photo_key = %s', keys[0])
    before = await _served(shared)
    assert list(before) == shared.ids([1, 2, 3, 5])

    carried = pair.carry()
    _switch(pg, pair)

    assert await _served(shared) == before
    assert carried.photos_in_trash == 1
    assert _sql(
        pg,
        'SELECT trashed_at IS NOT NULL, hidden, archived FROM photo_state WHERE photo_key = %s',
        keys[0],
    ) == [(True, True, True)]
    assert _sql(pg, 'SELECT count(*) FROM claims WHERE withdraws_claim_id = %s', release) == [(1,)]

    pair._carry(pair.live_name, pair.restored_name, carried.shares.since_the_dump)
    _switch(pg, pair)

    assert await _served(shared) == before


def _rule(pg: Any, project: uuid.UUID, kind: str, subject: dict[str, Any]) -> None:
    _sql(
        pg,
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
        "VALUES (%s, %s, %s, 'block', 1)",
        project,
        kind,
        Jsonb(subject),
    )


def _object(pg: Any, project: uuid.UUID, photo: int, class_id: int) -> None:
    ((item, crop),) = _sql(
        pg,
        'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, gen_random_uuid()) '
        'RETURNING item_key, crop_id',
        project,
        photo,
    )
    _sql(
        pg,
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, region_revision, class_id, created_at, updated_at) '
        "VALUES (%s, %s, %s, %s, '{0.1,0.1,0.3,0.3}', 0.04, 0, 'detector', 1, 1, %s, now(), now())",
        item,
        project,
        photo,
        crop,
        class_id,
    )


@pytest.mark.asyncio
async def test_what_a_rule_reads_in_a_photo_now_stays_kept_out_after_a_restore(
    pg: Any, pair: Pair, world: dict[str, Any], served_real: None
) -> None:
    """The copy lacks what the rules read: the object, the text, the date and the place came after the dump."""
    project, keys = world['project'], world['keys']
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        shared = make_share(world, conn)
        _used_owner(conn)
    _sql(
        pg,
        'INSERT INTO class_registries (project_id) VALUES (%s) ON CONFLICT DO NOTHING',
        project,
    )
    _sql(
        pg,
        "INSERT INTO project_classes (project_id, class_id, name, name_key) VALUES (%s, 901, 'kayak', 'kayak')",
        project,
    )
    with _server(pg) as conn:
        _alone(conn, pair.live_name)
    pair.snapshot()  # what the dump holds

    _object(pg, project, keys[0], 901)
    _rule(pg, project, 'class', {'class_name': 'kayak'})
    _sql(pg, 'DELETE FROM photo_search WHERE photo_key = %s', keys[1])
    _sql(
        pg,
        "INSERT INTO photo_search (photo_key, project_id, doc) VALUES (%s, %s, to_tsvector('simple', 'passport'))",
        keys[1],
        project,
    )
    _rule(pg, project, 'text', {'text': 'passport'})
    _sql(
        pg,
        "UPDATE photo_state SET taken_local = '2001-02-03 10:00' WHERE photo_key = %s",
        keys[2],
    )
    _rule(pg, project, 'date_range', {'from': '2001-02-03', 'to': '2001-02-03'})
    _sql(
        pg,
        'INSERT INTO photo_places (photo_key, project_id, analyser_id, country_code) '
        "VALUES (%s, %s, %s, 'FR')",
        keys[3],
        project,
        _analyser(pg, 'capture_parser'),
    )
    _rule(pg, project, 'place', {'country_code': 'FR'})
    before = await _served(shared)
    assert list(before) == shared.ids([4, 5])

    pair.carry()
    # each of the four by a decision of its own, and no photo beside them
    assert pair.restored(
        "SELECT photo_key, count(*) FROM photo_exclusions WHERE decision = 'forced' GROUP BY 1 ORDER BY 1"
    ) == [(k, 1) for k in keys[:4]]
    _switch(pg, pair)

    assert await _served(shared) == before


@pytest.mark.asyncio
async def test_the_undo_does_not_bring_back_a_photo_added_again_and_erased_since(
    pg: Any, pair: Pair, world: dict[str, Any], served_real: None
) -> None:
    project, keys = world['project'], world['keys']
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        shared = make_share(world, conn)
        _used_owner(conn)
    everything = await _served(shared)
    with _server(pg) as conn:
        _alone(conn, pair.live_name)
    pair.snapshot()
    # the photo came after the dump: the copy does not hold it, and never did
    pair.restored('DELETE FROM photos WHERE photo_key = %s', keys[0])
    pair.restored('DELETE FROM phone_sync_marks WHERE key1 = %s', keys[0])

    carried = pair.carry()
    _switch(pg, pair)
    added = _sql(
        pg,
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, %s, decode(md5('again'), 'hex'), 'p/again', 10, 4, "
        "3, 1, 'gpu', 'upload') RETURNING photo_key",
        project,
        shared.ids([0])[0],
    )[0][0]
    _sql(pg, 'DELETE FROM photos WHERE photo_key = %s', added)

    undone = pair._carry(pair.live_name, pair.restored_name, carried.shares.since_the_dump)
    _switch(pg, pair)

    assert undone.photos_in_trash == 1
    assert list(await _served(shared)) == list(everything)[1:]


@pytest.mark.asyncio
async def test_an_upload_in_progress_at_the_dump_never_lets_a_link_pass_its_limit_after_a_restore(
    pg: Any, pair: Pair, world: dict[str, Any], served_real: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        shared = make_share(world, conn)
        _used_owner(conn)
        up = await _upload_link(shared, max_files=3)

    async def dump() -> None:
        with _server(pg) as conn:
            _alone(conn, pair.live_name)
        pair.snapshot()

    async with _guest(up) as (scope, who):
        monkeypatch.setattr(
            uploads, 'ingest_uploaded', _ingest(up, 'success', 'success', meanwhile=dump)
        )
        await uploads.commit(scope, who, _body(100, 200), registry=None)
    pair.carry()
    _switch(pg, pair)

    held = 'SELECT count(*) FROM share_upload_reservations WHERE link_key = %s'
    counted = 'SELECT uploaded_files FROM share_links WHERE link_key = %s'
    # the live count came back with the link, and the dump's reservation of the same upload still holds
    assert _sql(pg, counted, up.link_key) == [(2,)]
    assert _sql(pg, held, up.link_key) == [(1,)]
    async with _guest(up) as (scope, who):
        monkeypatch.setattr(uploads, 'ingest_uploaded', _ingest(up, 'success'))
        await _refused(uploads.commit(scope, who, _body(100), registry=None))
        _sql(pg, "UPDATE share_upload_reservations SET created_at = now() - interval '3 hours'")
        await _refused(uploads.commit(scope, who, _body(100, 100), registry=None))
        assert await uploads.commit(scope, who, _body(100), registry=None) == [True]
    assert _sql(pg, counted, up.link_key) == [(3,)]


STOP_PAUSE = 7_081
"""An advisory lock of this test's own: the delete of a share waits for it between the share's row and its links."""


async def _until(shared: Any, waiting: str) -> None:
    async with asyncio.timeout(10):
        while shared.conn.execute(waiting).fetchone() is None:
            await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_stopping_the_share_is_no_deadlock_where_a_contribution_locks_its_link_first(
    shared: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = contextvars.copy_context()
    # a dump creates the foreign keys by name, the link's before the share's: the triggers fire in that order
    fk = 'fk_share_contributions_share_key_album_shares'
    shared.sql(f'ALTER TABLE share_contributions DROP CONSTRAINT {fk}')
    shared.sql(
        f'ALTER TABLE share_contributions ADD CONSTRAINT {fk} FOREIGN KEY (share_key) '
        'REFERENCES album_shares (share_key) ON DELETE CASCADE'
    )
    shared.sql(
        'CREATE FUNCTION pause_stop() RETURNS trigger LANGUAGE plpgsql AS '
        f'$$ BEGIN PERFORM pg_advisory_xact_lock({STOP_PAUSE}); RETURN NULL; END $$'
    )
    shared.sql(
        'CREATE TRIGGER pause_stop BEFORE DELETE ON share_links '
        'FOR EACH STATEMENT EXECUTE FUNCTION pause_stop()'
    )
    shared.sql('SELECT pg_advisory_lock(%s)', STOP_PAUSE)
    up = await _upload_link(shared)
    stopping: list[asyncio.Task[None]] = []
    resuming: list[asyncio.Task[None]] = []

    async def resume() -> None:
        try:  # once the upload waits for the delete
            await _until(
                shared,
                'SELECT 1 FROM pg_stat_activity d, pg_stat_activity w '
                "WHERE d.datname = current_database() AND d.query LIKE 'DELETE FROM album_shares%' "
                'AND d.pid = ANY(pg_blocking_pids(w.pid))',
            )
        finally:
            shared.sql('SELECT pg_advisory_unlock(%s)', STOP_PAUSE)

    async def stop() -> None:
        stopping.append(asyncio.create_task(_stop_sharing(shared), context=outside.copy()))
        await _until(
            shared,
            'SELECT 1 FROM pg_stat_activity WHERE datname = current_database() '
            "AND query LIKE 'DELETE FROM album_shares%' AND wait_event = 'advisory'",
        )
        resuming.append(asyncio.create_task(resume()))

    async with _guest(up) as (scope, who):
        monkeypatch.setattr(uploads, 'ingest_uploaded', _ingest(up, 'success', meanwhile=stop))
        with pytest.raises(RequestRejectedError) as gone:
            await uploads.commit(scope, who, _body(100), registry=None)
    await resuming[0]
    await stopping[0]
    assert (gone.value.status_code, gone.value.detail['error']) == (404, 'share_not_found')

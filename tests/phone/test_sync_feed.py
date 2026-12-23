"""The feed on a real PostgreSQL (pending the wave run): order, acks, the horizon, resets, refusals, the
prune and the restore settle (chapter 16 INTERFACE section 5, gate row "Feed conformance").

Photos come through the catalogue's own writer (``insert_photos``), so the marking triggers write their
marks; a device row and checkpoints are written as the superuser. The stream is read through the service
the route calls (``feed.open_stream`` then ``feed.lines``), the acks through ``acks.post_acks``.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from fixtures.job_rows import sql

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.phone import SyncAckRequest, SyncResetRequest, SyncStreamRequest
from src.services.phone import acks, feed, prune


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60
PHOTOS = ['photo.v2']


def _helpers() -> Any:
    from tests.phone import test_sync_marks

    return test_sync_marks


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


def _device(pg: Any, project: uuid.UUID) -> str:
    device_id = str(uuid.uuid4())
    sql(
        pg,
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, '
        "os_version, app_version) VALUES (%s, %s, gen_random_uuid(), 'phone', 'ios', '26.1', '1.0')",
        project,
        device_id,
    )
    return device_id


def stream(
    project: uuid.UUID,
    device_id: str,
    kinds: list[str] | None = None,
    *,
    reset: bool = False,
    credential: uuid.UUID | None = None,
    stop_after: int | None = None,
) -> list[Any]:
    async def run() -> list[Any]:
        request = SyncStreamRequest(device_id=device_id, kinds=kinds or PHOTOS, reset=reset)
        opened = await feed.open_stream(project, request, credential)
        out = []
        async for line in feed.lines(opened):
            out.append(line)
            if stop_after is not None and len(out) == stop_after:
                break
        return out

    return _run(run())


def ack(project: uuid.UUID, device_id: str, *values: str) -> None:
    _run(acks.post_acks(project, SyncAckRequest(device_id=device_id, acks=list(values)), None))


def ack_complete(project: uuid.UUID, device_id: str, lines: list[Any]) -> None:
    assert lines[-1].type == 'sync.complete.v1'
    ack(project, device_id, *lines[-1].data.acks)


def _image(pg: Any, photo: int) -> str:
    return _helpers()._image_id(pg, photo).hex


def _seen(lines: list[Any]) -> dict[str, str]:
    """The phone's store after applying ``lines``: image id -> the last line type about it."""
    out: dict[str, str] = {}
    for line in lines:
        if line.type in ('photo.v2', 'photo.delete.v2'):
            out[line.data.image_id] = line.type
    return out


# --- order, the cut and the resume -----------------------------------------------------------------------


def test_a_three_page_stream_cut_at_every_line_and_resumed_loses_and_repeats_nothing(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_SYNC_PAGE', '2')
    helpers = _helpers()
    project = helpers._library(pg)
    photos = helpers._photos(project, 6)
    sql(pg, 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', photos[1])
    device_id = _device(pg, project)
    whole = stream(project, device_id)
    body = [(x.type, x.ack) for x in whole[:-1]]
    assert len(body) == 6
    assert _seen(whole) == {
        _image(pg, p): 'photo.delete.v2' if p == photos[1] else 'photo.v2' for p in photos
    }
    for cut in range(1, len(body) + 1):
        _run(
            acks.drop_acks(project, SyncResetRequest(device_id=device_id, kinds=['photo.v2']), None)
        )
        first = stream(project, device_id, stop_after=cut)
        ack(project, device_id, first[-1].ack)
        rest = stream(project, device_id)
        assert [(x.type, x.ack) for x in first + rest[:-1]] == body


def test_an_ack_sent_twice_or_an_older_one_changes_nothing(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    helpers._photos(project, 3)
    device_id = _device(pg, project)
    lines = stream(project, device_id)
    ack(project, device_id, lines[1].ack)
    ack(project, device_id, lines[1].ack, lines[0].ack)
    rest = stream(project, device_id)
    assert [x.ack for x in rest[:-1]] == [lines[2].ack]


# --- the horizon: two writers committing out of order are both seen ----------------------------------


def test_two_writers_committing_out_of_order_are_both_seen(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    first, second = helpers._photos(project, 2)
    device_id = _device(pg, project)
    ack_complete(project, device_id, stream(project, device_id))
    with psycopg.connect(pg.conninfo('super')) as slow:
        slow.execute('UPDATE photo_state SET favourite = true WHERE photo_key = %s', (first,))
        sql(pg, 'UPDATE photo_state SET favourite = true WHERE photo_key = %s', second)
        during = stream(project, device_id)
        assert _seen(during) == {}
        ack_complete(project, device_id, during)
        slow.commit()
    after = stream(project, device_id)
    assert set(_seen(after)) == {_image(pg, first), _image(pg, second)}


# --- resets ---------------------------------------------------------------------------------------------


def _set_ack(pg: Any, device_id: str, xid_sql: str) -> None:
    sql(
        pg,
        'INSERT INTO phone_sync_checkpoints (device_key, project_id, kind, ack_xid, ack_key1, ack_key2) '
        f'SELECT device_key, project_id, 1, {xid_sql}, 0, 0 FROM phone_devices WHERE device_id = %s '  # nosec B608  test constant
        'ON CONFLICT (device_key, kind) DO UPDATE SET ack_xid = EXCLUDED.ack_xid',
        device_id,
    )


def test_an_ahead_checkpoint_gets_only_a_reset_and_the_next_stream_starts_over(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    helpers._photos(project, 2)
    device_id = _device(pg, project)
    _set_ack(
        pg, device_id, '(pg_snapshot_xmax(pg_current_snapshot())::text::bigint + 1000)::text::xid8'
    )
    (only,) = stream(project, device_id)
    assert only.type == 'sync.reset.v1'
    assert only.data.reason == 'ahead'
    again = stream(project, device_id)
    assert again[-1].type == 'sync.complete.v1'
    assert len(again) == 3


def test_a_checkpoint_below_the_floor_gets_only_a_reset(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    helpers._photos(project, 1)
    device_id = _device(pg, project)
    _set_ack(pg, device_id, "'5'::xid8")
    sql(
        pg,
        'INSERT INTO phone_sync_floors (project_id, pruned_below) VALUES (%s, %s::xid8)',
        project,
        '6',
    )
    (only,) = stream(project, device_id)
    assert (only.type, only.data.reason) == ('sync.reset.v1', 'pruned')


def test_a_requested_reset_is_a_reset_line_alone(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    helpers._photos(project, 1)
    device_id = _device(pg, project)
    ack_complete(project, device_id, stream(project, device_id))
    (only,) = stream(project, device_id, reset=True)
    assert (only.type, only.data.reason) == ('sync.reset.v1', 'requested')
    assert len(stream(project, device_id)) == 2


# --- refusals ---------------------------------------------------------------------------------------------


def test_an_unknown_kind_in_an_ack_is_422_and_another_principal_s_device_is_404(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    device_id = _device(pg, project)
    with pytest.raises(RequestRejectedError) as unknown:
        ack(project, device_id, 'photo.v1:5:1:0')
    assert (unknown.value.status_code, unknown.value.detail['error']) == (422, 'sync_type_unknown')
    with pytest.raises(RequestRejectedError) as theirs:
        stream(project, device_id, credential=uuid.uuid4())
    assert (theirs.value.status_code, theirs.value.detail['error']) == (404, 'device_not_found')
    with pytest.raises(RequestRejectedError) as missing:
        stream(project, str(uuid.uuid4()))
    assert missing.value.status_code == 404


# --- the prune ---------------------------------------------------------------------------------------------


def _prune(project: uuid.UUID) -> int:
    return _run(prune.prune_library(project, deadline=float('inf')))


def test_a_caught_up_device_is_not_reset_by_a_later_prune_and_a_stale_one_is(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    gone, _kept = helpers._photos(project, 2)
    sql(pg, 'DELETE FROM photos WHERE photo_key = %s', gone)
    current, stale = _device(pg, project), _device(pg, project)
    ack_complete(project, stale, stream(project, stale))
    sql(
        pg,
        "UPDATE phone_sync_checkpoints SET ack_xid = '3'::xid8, updated_at = now() - interval '90 days' "
        'WHERE device_key = (SELECT device_key FROM phone_devices WHERE device_id = %s)',
        stale,
    )
    ack_complete(project, current, stream(project, current))
    assert _prune(project) == 1
    assert stream(project, current)[-1].type == 'sync.complete.v1'
    (reset,) = stream(project, stale)
    assert (reset.type, reset.data.reason) == ('sync.reset.v1', 'pruned')


def test_no_mark_of_an_erased_photo_goes_while_a_restore_can_be_undone(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    gone, _kept = helpers._photos(project, 2)
    sql(pg, 'DELETE FROM photos WHERE photo_key = %s', gone)
    kept_library = [True]

    async def kept() -> bool:
        return kept_library[0]

    monkeypatch.setattr(prune, 'restore_can_be_undone', kept)

    def marks() -> Any:
        return sql(
            pg,
            'SELECT count(*) FROM phone_sync_marks WHERE project_id = %s AND deleted',
            project,
        )

    _run(prune.tick())
    assert marks() == [(1,)]
    kept_library[0] = False
    _run(prune.tick())
    assert marks() == [(0,)]


def _raise_floor(pg: Any, project: uuid.UUID) -> None:
    """The library's floor at the settled horizon of now, as a prune that deleted something leaves it: above
    every transaction that wrote a mark before."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('SELECT pg_current_xact_id()')
        conn.execute(
            'INSERT INTO phone_sync_floors (project_id, pruned_below) '
            'SELECT %s, pg_snapshot_xmin(pg_current_snapshot()) '
            'ON CONFLICT (project_id) DO UPDATE SET pruned_below = EXCLUDED.pruned_below',
            (project,),
        )


def test_a_device_that_starts_over_under_a_floor_is_not_reset_again_when_it_acks_rows_older_than_it(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a reset the device reads from nothing; its first page acks a row whose transaction is older than
    the floor, and that checkpoint must still move up to the horizon (row ``feed_pruned_checkpoint_reset_once``)."""
    monkeypatch.setenv('OP_PHONE_SYNC_PAGE', '2')
    helpers = _helpers()
    project = helpers._library(pg)
    photos = helpers._photos(project, 5)
    _raise_floor(pg, project)
    device_id = _device(pg, project)
    first = stream(project, device_id, stop_after=2)
    ack(project, device_id, first[-1].ack)
    rest = stream(project, device_id)
    assert rest[0].type != 'sync.reset.v1'
    assert set(_seen(first + rest)) == {_image(pg, p) for p in photos}
    ack_complete(project, device_id, rest)
    (done,) = stream(project, device_id)
    assert done.type == 'sync.complete.v1'


def test_a_device_whose_stream_began_before_the_floor_rose_stays_below_it_and_is_reset(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stream already running when a prune batch commits may have missed a tombstone it was about to read:
    its completion ack must not hide that, so the next stream is a reset."""
    monkeypatch.setenv('OP_PHONE_SYNC_PAGE', '2')
    helpers = _helpers()
    project = helpers._library(pg)
    helpers._photos(project, 5)
    _raise_floor(pg, project)
    device_id = _device(pg, project)
    first = stream(project, device_id, stop_after=2)
    ack(project, device_id, first[-1].ack)
    rest = stream(project, device_id)
    _raise_floor(pg, project)
    ack_complete(project, device_id, rest)
    (reset,) = stream(project, device_id)
    assert (reset.type, reset.data.reason) == ('sync.reset.v1', 'pruned')


# --- the restore settle --------------------------------------------------------------------------------------


def _settle(pg: Any) -> None:
    """Chapter 11's step 6 as far as the phones go: ``restore.settle_phone_sync`` in one transaction that
    sees every library (the restore's owner role), at ``pg_snapshot_xmin`` read in it."""
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import Session

    from src.services.phone import restore

    engine = create_engine(pg.url('super'))
    try:
        with Session(engine) as session, session.begin():
            found = session.execute(text('SELECT pg_snapshot_xmin(pg_current_snapshot())::text'))
            restore.settle_phone_sync(session, str(found.scalar_one()))
    finally:
        engine.dispose()


def test_a_restore_resets_every_device_once_and_the_resync_is_the_view(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    photos = helpers._photos(project, 3)
    device_id = _device(pg, project)
    ack_complete(project, device_id, stream(project, device_id))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ahead = conn.execute(
            'SELECT pg_snapshot_xmax(pg_current_snapshot())::text::bigint + 5000'
        ).fetchone()
        assert ahead is not None
        conn.execute(
            'UPDATE phone_sync_marks SET sync_xid = %s::text::xid8 WHERE project_id = %s',
            (ahead[0], project),
        )
        conn.execute(
            'UPDATE phone_sync_checkpoints SET ack_xid = %s::text::xid8 WHERE project_id = %s',
            (ahead[0] + 10, project),
        )
    _settle(pg)
    (reset,) = stream(project, device_id)
    assert reset.type == 'sync.reset.v1'
    again = stream(project, device_id)
    assert set(_seen(again)) == {_image(pg, p) for p in photos}
    ack_complete(project, device_id, again)
    assert stream(project, device_id)[-1].type == 'sync.complete.v1'


# --- a photo that becomes processed after the upload, under a person rule -----------------------------------


def test_a_photo_processed_after_its_upload_arrives_while_a_person_rule_exists(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    (photo,) = helpers._photos(project, 1)
    helpers._rule(pg, project, 'person', {'entity_key': 1})
    device_id = _device(pg, project)
    first = stream(project, device_id)
    assert _seen(first) == {_image(pg, photo): 'photo.delete.v2'}
    ack_complete(project, device_id, first)
    analyser = helpers._analyser(pg)
    sql(
        pg,
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "VALUES (%s, %s, 'face_detector', %s, 'done')",
        photo,
        project,
        analyser,
    )
    assert _seen(stream(project, device_id)) == {_image(pg, photo): 'photo.v2'}


def test_a_photo_row_serves_the_hdr_kind_of_its_capture_row_and_null_before_it_is_read(
    pg: Any,
) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    read, unread = helpers._photos(project, 2)
    sql(
        pg,
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, hdr_kind) '
        "VALUES (%s, %s, %s, 'ok', 'gain_map')",
        read,
        project,
        helpers._analyser(pg),
    )
    device_id = _device(pg, project)
    rows = {
        line.data.image_id: line.data.hdr_kind
        for line in stream(project, device_id)
        if line.type == 'photo.v2'
    }
    assert rows == {_image(pg, read): 'gain_map', _image(pg, unread): None}


def test_the_stream_answers_at_the_horizon_with_every_kind_acked(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    helpers._photos(project, 1)
    device_id = _device(pg, project)
    kinds = ['photo.v2', 'album.v1', 'album_member.v1']
    lines = stream(project, device_id, kinds)
    done = lines[-1]
    assert done.data.acks == [f'{k}:{done.data.horizon}:0:0' for k in kinds]

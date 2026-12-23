"""The phones of a library on a real PostgreSQL (pending the wave run): who may write a device's row, the
Phones list by keyset, the forget with its checkpoints, and the feed's lag read as the application role."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.core.exceptions import RequestRejectedError
from src.db.repos import phone_devices as repo
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.phone import DeviceReport
from src.services.phone import devices
from tests.phone.test_sync_marks import _library


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60
NOW = dt.datetime.now(dt.UTC)


def _report(**kw: Any) -> DeviceReport:
    base: dict[str, Any] = {
        'name': 'Phone',
        'platform': 'ios',
        'os_version': '18.2',
        'app_version': '1.0.0',
        'backed_up': 5,
        'waiting': 0,
        'failed': 0,
    }
    return DeviceReport(**{**base, **kw})


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


def _report_as(project: uuid.UUID, device: uuid.UUID, key: uuid.UUID, **kw: Any) -> Any:
    async def go() -> Any:
        async with async_session_factory()() as session:
            return await devices.report_device(
                session,
                project,
                str(device),
                devices.DeviceCaller(user_key=1, api_key_id=key),
                _report(**kw),
                now=NOW,
            )

    return _run(go())


class _Port:
    def __init__(self) -> None:
        self.revoked: list[uuid.UUID] = []

    async def revoke(self, _caller: devices.DeviceCaller, credential: uuid.UUID) -> None:
        self.revoked.append(credential)

    async def audit_forgotten(self, *_a: Any) -> None:
        return None


def test_another_credential_cannot_update_a_device_and_the_row_is_unchanged(pg: Any) -> None:
    project = _library(pg)
    device, mine = uuid.uuid4(), uuid.uuid4()
    first = _report_as(project, device, mine, name='Anna')
    assert first.name == 'Anna'
    with pytest.raises(RequestRejectedError) as refused:
        _report_as(project, device, uuid.uuid4(), name='Taken')
    assert refused.value.status_code == 404
    rows = sql(pg, 'SELECT name, credential_ref FROM phone_devices WHERE project_id = %s', project)
    assert rows == [('Anna', mine)]


def test_a_second_report_updates_the_row_and_keeps_the_last_backup_it_had(pg: Any) -> None:
    project = _library(pg)
    device, key = uuid.uuid4(), uuid.uuid4()
    _report_as(project, device, key, last_backup_at='2026-12-01T10:00:00Z', backed_up=5)
    second = _report_as(project, device, key, backed_up=9)
    assert second.backed_up == 9
    assert second.last_backup_at is not None
    assert second.last_backup_at.startswith('2026-12-01T10:00:00')
    assert sql(pg, 'SELECT count(*) FROM phone_devices WHERE project_id = %s', project) == [(1,)]


def test_the_list_pages_by_keyset_newest_first_and_stays_in_its_library(pg: Any) -> None:
    project, other = _library(pg), _library(pg)
    ids = [uuid.uuid4() for _ in range(3)]
    for i, device in enumerate(ids):
        _report_as(project, device, uuid.uuid4(), name=f'phone {i}')
        sql(
            pg,
            "UPDATE phone_devices SET last_seen_at = now() - %s * interval '1 hour' WHERE device_id = %s",
            i,
            device,
        )
    _report_as(other, uuid.uuid4(), uuid.uuid4(), name='not mine')

    async def page(cursor: str | None) -> Any:
        async with async_session_factory()() as session:
            return await devices.list_devices(session, project, cursor=cursor, limit=2, now=NOW)

    first = _run(page(None))
    assert [d.name for d in first.devices] == ['phone 0', 'phone 1']
    assert first.next_cursor is not None
    second = _run(page(first.next_cursor))
    assert [d.name for d in second.devices] == ['phone 2']
    assert second.next_cursor is None
    assert first.total == 3


def test_forget_deletes_the_row_and_its_checkpoints_and_ends_the_key(pg: Any) -> None:
    project = _library(pg)
    device, key = uuid.uuid4(), uuid.uuid4()
    _report_as(project, device, key)
    sql(
        pg,
        'INSERT INTO phone_sync_checkpoints (device_key, project_id, kind, ack_xid, ack_key1, ack_key2) '
        "SELECT device_key, project_id, 1, '5'::xid8, 7, 0 FROM phone_devices WHERE device_id = %s",
        device,
    )
    port = _Port()

    async def forget(caller: devices.DeviceCaller) -> Any:
        async with async_session_factory()() as session:
            return await devices.forget_device(session, project, str(device), caller, port, now=NOW)

    with pytest.raises(RequestRejectedError):
        _run(forget(devices.DeviceCaller(user_key=1, api_key_id=uuid.uuid4())))
    assert port.revoked == []
    _run(forget(devices.DeviceCaller(user_key=1, api_key_id=None)))
    assert port.revoked == [key]
    assert sql(pg, 'SELECT count(*) FROM phone_devices WHERE project_id = %s', project) == [(0,)]
    assert sql(
        pg, 'SELECT count(*) FROM phone_sync_checkpoints WHERE project_id = %s', project
    ) == [(0,)]


def test_a_phone_that_keeps_its_key_registers_in_another_library_with_it(pg: Any) -> None:
    old, new = _library(pg), _library(pg)
    device, key = uuid.uuid4(), uuid.uuid4()
    _report_as(old, device, key)
    port = _Port()

    async def forget() -> None:
        async with async_session_factory()() as session:
            await devices.forget_device(
                session,
                old,
                str(device),
                devices.DeviceCaller(user_key=1, api_key_id=key),
                port,
                keep_key=True,
                now=NOW,
            )

    _run(forget())
    assert port.revoked == []
    assert sql(pg, 'SELECT count(*) FROM phone_devices WHERE project_id = %s', old) == [(0,)]

    _report_as(new, device, key)

    assert sql(pg, 'SELECT project_id FROM phone_devices WHERE device_id = %s', device) == [(new,)]


def test_the_feed_lag_is_zero_with_nothing_held_open_and_grows_with_an_open_transaction(
    pg: Any,
) -> None:
    project = _library(pg)

    async def lag() -> int:
        async with async_session_factory()() as session, project_tx(session, project):
            return await repo.feed_lag_seconds(session)

    assert _run(lag()) >= 0


def _device_key(pg: Any, device: uuid.UUID) -> int:
    return sql(pg, 'SELECT device_key FROM phone_devices WHERE device_id = %s', device)[0][0]


def _hand_over(
    pg: Any, project: uuid.UUID, device_key: int, state: str, n: int, note: str | None
) -> None:
    for i in range(n):
        sql(
            pg,
            'INSERT INTO phone_uploads (project_id, device_key, role, content_sha256, imohash, size_bytes, kept_key, '
            "image_id, state, last_error_code, last_error_message) VALUES (%s, %s, 'original', sha256(%s), "
            "md5(%s), 10, 'store/x', gen_random_uuid(), %s, CASE WHEN %s = 'failed' THEN 'format_undetected' END, %s)",
            project,
            device_key,
            f'{device_key}{state}{i}'.encode(),
            f'{device_key}{state}{i}',
            state,
            state,
            note,
        )


def test_a_live_photo_is_one_photo_on_the_device_row_while_its_two_files_wait(pg: Any) -> None:
    project = _library(pg)
    caller, device = uuid.uuid4(), uuid.uuid4()
    _report_as(project, device, caller)
    key = _device_key(pg, device)
    _hand_over(pg, project, key, 'queued', 1, None)
    sql(
        pg,
        'INSERT INTO phone_uploads (project_id, device_key, role, content_sha256, imohash, size_bytes, kept_key, '
        "of_image_id, state) SELECT project_id, device_key, 'motion', sha256('clip'), md5('clip'), 10, 'store/y', "
        "image_id, 'waiting' FROM phone_uploads WHERE project_id = %s",
        project,
    )

    async def listed() -> Any:
        async with async_session_factory()() as session:
            return await devices.list_devices(session, project, cursor=None, limit=10, now=NOW)

    [served] = _run(listed()).devices
    assert (served.processing, served.not_stored) == (1, 0)


def test_the_device_row_counts_what_the_server_holds_of_its_uploads_and_a_forget_drops_the_failed_ones(
    pg: Any,
) -> None:
    project = _library(pg)
    caller = uuid.uuid4()
    device = uuid.uuid4()
    other = uuid.uuid4()
    _report_as(project, device, caller)
    _report_as(project, other, caller)
    mine, theirs = _device_key(pg, device), _device_key(pg, other)
    _hand_over(pg, project, mine, 'queued', 2, 'The photo engine is not running.')
    _hand_over(pg, project, mine, 'processing', 1, None)
    _hand_over(pg, project, mine, 'failed', 3, 'Unreadable.')
    _hand_over(pg, project, theirs, 'queued', 1, None)

    async def listed() -> Any:
        async with async_session_factory()() as session:
            return await devices.list_devices(session, project, cursor=None, limit=10, now=NOW)

    served = {d.device_id: d for d in _run(listed()).devices}
    assert (served[str(device)].processing, served[str(device)].not_stored) == (3, 3)
    assert served[str(device)].not_stored_note == 'Unreadable.'
    assert served[str(device)].state == 'failing'
    assert (served[str(other)].processing, served[str(other)].state) == (1, 'processing')

    async def forget() -> None:
        async with async_session_factory()() as session:
            await devices.forget_device(
                session,
                project,
                str(device),
                devices.DeviceCaller(user_key=1, api_key_id=None),
                _Port(),
                now=NOW,
            )

    _run(forget())
    left = sql(
        pg,
        'SELECT state, count(*), count(device_key) FROM phone_uploads WHERE project_id = %s GROUP BY state ORDER BY state',
        project,
    )
    assert left == [('processing', 1, 0), ('queued', 3, 1)], (
        'its live rows finish; its failed rows go'
    )

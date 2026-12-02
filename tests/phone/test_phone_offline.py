"""The phone app's devices, backup answers, media gate, configuration and import kind, with no database.

Services are called with their repository functions replaced; the routes are driven through a small app that
carries the real router, the project bound by a dependency and the credential by an override (chapter 13's
``authenticate`` joins this line later). Every test that needs rows is in the database tier beside this file
(``test_devices.py``, ``test_verify.py``, ``test_phone_media.py``, ``test_import_phone.py``).
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import phone_devices as repo
from src.domain import phone_words as words
from src.schemas.curation.phone import DeviceReport
from src.services.phone import devices


SESSION: Any = None  # the repository functions are replaced, so no session is touched
PROJECT = uuid.uuid4()
DEVICE = '6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'
KEY = uuid.uuid4()
NOW = dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.UTC)


# --- the served state of a device ------------------------------------------------------------------


def _row(**kw: Any) -> repo.DeviceRow:
    base: dict[str, Any] = {
        'device_key': 7,
        'device_id': uuid.UUID(DEVICE),
        'credential_ref': KEY,
        'name': "Anna's iPhone",
        'platform': 'ios',
        'os_version': '18.2',
        'app_version': '1.0.0',
        'created_at': NOW - dt.timedelta(days=30),
        'last_seen_at': NOW - dt.timedelta(minutes=5),
        'last_backup_at': NOW - dt.timedelta(minutes=6),
        'backed_up': 100,
        'waiting': 0,
        'failed': 0,
        'last_error': None,
        'settings': {'upload_on_cellular': False},
    }
    return repo.DeviceRow(**{**base, **kw})


@pytest.mark.parametrize(
    ('kw', 'state', 'label'),
    [
        ({}, 'backed_up', 'Backed up'),
        ({'waiting': 3}, 'waiting', 'Waiting'),
        ({'failed': 1}, 'failing', 'Failing'),
        ({'last_error': 'The disk is full.'}, 'failing', 'Failing'),
        ({'failed': 1, 'waiting': 4}, 'failing', 'Failing'),
        ({'last_seen_at': NOW - dt.timedelta(days=9)}, 'not_seen', 'Not seen for 9 days'),
        (
            {'last_seen_at': NOW - dt.timedelta(days=9), 'failed': 2},
            'not_seen',
            'Not seen for 9 days',
        ),
    ],
)
def test_a_device_is_described_in_served_words(kw: dict[str, Any], state: str, label: str) -> None:
    served = devices.as_wire(_row(**kw), NOW)
    assert (served.state, served.state_label) == (state, label)
    assert served.device_id == DEVICE
    assert served.last_seen_at.endswith('+00:00') or served.last_seen_at.endswith('Z')


def test_a_phone_seen_a_day_ago_is_still_backed_up() -> None:
    served = devices.as_wire(_row(last_seen_at=NOW - dt.timedelta(days=1)), NOW)
    assert served.state == 'backed_up'


# --- register or update ----------------------------------------------------------------------------


def _report(**kw: Any) -> DeviceReport:
    base: dict[str, Any] = {
        'name': "Anna's iPhone",
        'platform': 'ios',
        'os_version': '18.2',
        'app_version': '1.0.0',
        'backed_up': 100,
        'waiting': 0,
        'failed': 0,
    }
    return DeviceReport(**{**base, **kw})


class _Calls:
    def __init__(self) -> None:
        self.upserts: list[dict[str, Any]] = []
        self.deleted: list[uuid.UUID] = []
        self.order: list[str] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    seen = _Calls()
    stored: dict[uuid.UUID, repo.DeviceRow] = {}

    async def upsert(_s: Any, _p: Any, device_id: uuid.UUID, credential: uuid.UUID, **fields: Any):
        seen.upserts.append({'device_id': device_id, 'credential': credential, **fields})
        held = stored.get(device_id)
        if held is not None and held.credential_ref != credential:
            return None
        row = _row(device_id=device_id, credential_ref=credential)
        stored[device_id] = row
        return row

    async def by_id(_s: Any, _p: Any, device_id: uuid.UUID):
        return stored.get(device_id)

    async def delete(_s: Any, _p: Any, device_id: uuid.UUID) -> bool:
        seen.order.append('delete')
        seen.deleted.append(device_id)
        return stored.pop(device_id, None) is not None

    monkeypatch.setattr(repo, 'upsert_device', upsert)
    monkeypatch.setattr(repo, 'device_by_id', by_id)
    monkeypatch.setattr(repo, 'delete_device', delete)
    monkeypatch.setattr(devices, 'project_tx', _tx)
    seen.stored = stored  # type: ignore[attr-defined]
    return seen


class _Tx:
    async def __aenter__(self) -> Any:
        return None

    async def __aexit__(self, *_a: object) -> None:
        return None


def _tx(_session: Any, _project: Any) -> _Tx:
    return _Tx()


def _caller(key: uuid.UUID | None = KEY, user: int = 1) -> devices.DeviceCaller:
    return devices.DeviceCaller(user_key=user, api_key_id=key)


@pytest.mark.asyncio
async def test_the_first_report_stores_the_credential_and_serves_the_device(calls: _Calls) -> None:
    served = await devices.report_device(SESSION, PROJECT, DEVICE, _caller(), _report(), now=NOW)
    assert calls.upserts[0]['credential'] == KEY
    assert served.name == "Anna's iPhone"
    assert served.state == 'backed_up'


@pytest.mark.asyncio
async def test_a_device_of_another_credential_is_not_found_and_not_written(calls: _Calls) -> None:
    await devices.report_device(SESSION, PROJECT, DEVICE, _caller(), _report(), now=NOW)
    with pytest.raises(RequestRejectedError) as refused:
        await devices.report_device(
            SESSION, PROJECT, DEVICE, _caller(uuid.uuid4()), _report(name='Taken'), now=NOW
        )
    assert refused.value.status_code == 404
    assert refused.value.detail['error'] == 'device_not_found'
    assert refused.value.detail['message'] == words.REFUSAL_WORDS['device_not_found']


@pytest.mark.asyncio
async def test_a_browser_session_cannot_report_a_device(calls: _Calls) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await devices.report_device(SESSION, PROJECT, DEVICE, _caller(None), _report(), now=NOW)
    assert (refused.value.status_code, refused.value.detail['error']) == (401, 'credential_refused')
    assert calls.upserts == []


@pytest.mark.asyncio
async def test_a_last_backup_that_is_not_a_time_is_refused(calls: _Calls) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await devices.report_device(
            SESSION, PROJECT, DEVICE, _caller(), _report(last_backup_at='yesterday'), now=NOW
        )
    assert refused.value.status_code == 422
    assert calls.upserts == []


@pytest.mark.asyncio
async def test_a_report_time_keeps_its_zone(calls: _Calls) -> None:
    await devices.report_device(
        SESSION, PROJECT, DEVICE, _caller(), _report(last_backup_at='2026-12-02T11:00:00Z'), now=NOW
    )
    assert calls.upserts[0]['last_backup_at'] == dt.datetime(2026, 12, 2, 11, 0, tzinfo=dt.UTC)


# --- forget -----------------------------------------------------------------------------------------


class _Port:
    def __init__(self, order: list[str], *, refuse: bool = False) -> None:
        self.order = order
        self.refuse = refuse
        self.revoked: list[uuid.UUID] = []
        self.audited: list[uuid.UUID] = []

    async def revoke(self, _caller: devices.DeviceCaller, credential: uuid.UUID) -> None:
        self.order.append('revoke')
        if self.refuse:
            raise RuntimeError('the key service is down')
        self.revoked.append(credential)

    async def audit_forgotten(
        self, _caller: devices.DeviceCaller, _project: uuid.UUID, device_id: uuid.UUID
    ) -> None:
        self.order.append('audit')
        self.audited.append(device_id)


@pytest.mark.asyncio
async def test_forget_revokes_the_key_then_deletes_the_rows_and_audits(calls: _Calls) -> None:
    await devices.report_device(SESSION, PROJECT, DEVICE, _caller(), _report(), now=NOW)
    port = _Port(calls.order)
    gone = await devices.forget_device(SESSION, PROJECT, DEVICE, _caller(None), port, now=NOW)
    assert port.revoked == [KEY]
    assert calls.order == ['revoke', 'delete', 'audit']
    assert gone.device_id == DEVICE
    assert calls.deleted == [uuid.UUID(DEVICE)]


@pytest.mark.asyncio
async def test_a_phone_may_forget_itself_with_its_own_key(calls: _Calls) -> None:
    await devices.report_device(SESSION, PROJECT, DEVICE, _caller(), _report(), now=NOW)
    port = _Port(calls.order)
    await devices.forget_device(SESSION, PROJECT, DEVICE, _caller(KEY), port, now=NOW)
    assert port.revoked == [KEY]


@pytest.mark.asyncio
async def test_another_phones_key_cannot_forget_a_device_and_nothing_is_revoked(
    calls: _Calls,
) -> None:
    await devices.report_device(SESSION, PROJECT, DEVICE, _caller(), _report(), now=NOW)
    port = _Port(calls.order)
    with pytest.raises(RequestRejectedError) as refused:
        await devices.forget_device(SESSION, PROJECT, DEVICE, _caller(uuid.uuid4()), port, now=NOW)
    assert refused.value.status_code == 404
    assert port.revoked == []
    assert calls.deleted == []


@pytest.mark.asyncio
async def test_forgetting_an_unknown_device_is_not_found(calls: _Calls) -> None:
    port = _Port(calls.order)
    with pytest.raises(RequestRejectedError) as refused:
        await devices.forget_device(SESSION, PROJECT, DEVICE, _caller(None), port, now=NOW)
    assert refused.value.detail['error'] == 'device_not_found'
    assert port.revoked == []


@pytest.mark.asyncio
async def test_when_the_key_service_fails_the_device_stays_and_a_retry_can_finish(
    calls: _Calls,
) -> None:
    await devices.report_device(SESSION, PROJECT, DEVICE, _caller(), _report(), now=NOW)
    with pytest.raises(RuntimeError):
        await devices.forget_device(
            SESSION, PROJECT, DEVICE, _caller(None), _Port(calls.order, refuse=True), now=NOW
        )
    assert calls.deleted == []
    await devices.forget_device(
        SESSION, PROJECT, DEVICE, _caller(None), _Port(calls.order), now=NOW
    )
    assert calls.deleted == [uuid.UUID(DEVICE)]


# --- the list ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(('lag', 'said'), [(0, False), (59, False), (60, True), (900, True)])
async def test_the_list_says_so_only_when_the_feed_is_held_back(
    monkeypatch: pytest.MonkeyPatch, lag: int, said: bool
) -> None:
    rows = [_row(device_key=k, last_seen_at=NOW - dt.timedelta(minutes=k)) for k in (3, 2, 1)]

    async def page(_s: Any, _p: Any, *, after: Any, limit: int) -> list[repo.DeviceRow]:
        assert after is None
        assert limit == 3
        return rows

    async def count(_s: Any, _p: Any, _cap: int) -> int:
        return 3

    async def lagged(_s: Any) -> int:
        return lag

    monkeypatch.setattr(repo, 'device_page', page)
    monkeypatch.setattr(repo, 'device_count', count)
    monkeypatch.setattr(repo, 'feed_lag_seconds', lagged)
    monkeypatch.setattr(devices, 'project_tx', _tx)
    served = await devices.list_devices(SESSION, PROJECT, cursor=None, limit=2, now=NOW)
    assert (served.feed_lag_s, served.feed_sentence is not None) == (lag, said)
    assert [d.name for d in served.devices] == ["Anna's iPhone"] * 2
    assert served.next_cursor is not None  # a third row exists
    assert served.total == 3


@pytest.mark.asyncio
async def test_a_cursor_of_another_list_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.curation.list_cursor import CursorError, encode_cursor

    monkeypatch.setattr(devices, 'project_tx', _tx)
    with pytest.raises(CursorError):
        await devices.list_devices(
            SESSION, PROJECT, cursor=encode_cursor('library_imports', ['x']), limit=2, now=NOW
        )

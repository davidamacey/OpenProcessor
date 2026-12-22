"""The phone app's devices, backup answers, media gate, configuration and import kind, with no database.

Services are called with their repository functions replaced; the routes are driven through a small app that
carries the real router, the project bound by a dependency and the credential by an override (chapter 13's
``authenticate`` joins this line later). Every test that needs rows is in the database tier beside this file
(``test_devices.py``, ``test_verify.py``, ``test_phone_media.py``, ``test_import_phone.py``).
"""

from __future__ import annotations

import base64
import datetime as dt
import uuid
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from fastapi.testclient import TestClient

from src.clients.photo_path_errors import PhotoPathError
from src.config.env import EnvError
from src.config.phone import PhoneSettings
from src.core.db_session import get_db
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db.repos import phone_devices as repo, phone_uploads as uploads
from src.domain import phone_processing, phone_words as words
from src.domain.phone_hint_kinds import kept_kinds
from src.routers.curation import phone as phone_router
from src.schemas.curation.admin_settings import PhoneSettings as PhoneSection
from src.schemas.curation.phone import DeviceReport
from src.schemas.curation.phone_backup import (
    BackupCheckRequest,
    CheckItem,
    VerifyItem,
    VerifyRequest,
)
from src.services.phone import backup, devices, media
from src.services.server_settings.model import ServerSettings
from tests._server_settings_fake import serve_server_settings


if TYPE_CHECKING:
    from pathlib import Path

SESSION: Any = None  # the repository functions are replaced, so no session is touched
PROJECT = uuid.uuid4()
DEVICE = '6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'
KEY = uuid.uuid4()
NOW = dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.UTC)
_NONE = uploads.DeviceUploads()
"""What a device that has handed the server nothing unfinished is served with."""


class _Accepted:
    """The accepted uploads the services read, replaced at the repository: what each read was asked."""

    def __init__(self) -> None:
        self.rows: dict[bytes, list[uploads.UploadRow]] = {}
        self.asked: list[list[bytes]] = []
        self.live: set[uuid.UUID] = set()
        self.live_asked: list[list[uuid.UUID]] = []
        self.by_device: dict[int, uploads.DeviceUploads] = {}
        self.summaries_asked: list[list[int]] = []
        self.failed_deleted: list[int] = []


@pytest.fixture(autouse=True)
def accepted(monkeypatch: pytest.MonkeyPatch) -> _Accepted:
    seen = _Accepted()

    async def by_content(
        _s: Any, _p: Any, shas: Sequence[bytes]
    ) -> dict[bytes, list[uploads.UploadRow]]:
        seen.asked.append(list(shas))
        return {sha: seen.rows[sha] for sha in shas if sha in seen.rows}

    async def live_original_ids(_s: Any, _p: Any, ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
        seen.live_asked.append(list(ids))
        return seen.live & set(ids)

    async def device_summaries(
        _s: Any, _p: Any, keys: Sequence[int]
    ) -> dict[int, uploads.DeviceUploads]:
        seen.summaries_asked.append(list(keys))
        return {k: seen.by_device[k] for k in keys if k in seen.by_device}

    async def delete_failed(_s: Any, _p: Any, device_key: int) -> int:
        seen.failed_deleted.append(device_key)
        return 0

    monkeypatch.setattr(uploads, 'by_content', by_content)
    monkeypatch.setattr(uploads, 'live_original_ids', live_original_ids)
    monkeypatch.setattr(uploads, 'device_summaries', device_summaries)
    monkeypatch.setattr(uploads, 'delete_failed_of_device', delete_failed)
    return seen


# --- settings ---------------------------------------------------------------------------------------


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> PhoneSettings:
    for name in (
        'OP_PUBLIC_URL',
        'OP_PHONE_UPLOAD_PUBLIC_URL',
        'PHONE_UPLOAD_PORT',
        'OP_PHONE_SYNC_PAGE',
        'OP_PHONE_TOMBSTONE_DAYS',
        'OP_PHONE_UPLOAD_MAX_BYTES',
        'OP_PHONE_UPLOAD_EXPIRE_H',
        'OP_PHONE_UPLOAD_ROOT',
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return PhoneSettings.from_env()


def test_the_defaults_are_the_interface_values(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    assert (s.sync_page, s.tombstone_days, s.upload_expire_hours) == (1_000, 60, 72)
    assert str(s.upload_root) == '/data/store/phone-uploads'
    assert s.upload_max_bytes == 4 * 1024**3  # 4 GiB


def test_the_upload_address_is_the_public_host_with_https_and_the_upload_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _settings(monkeypatch, OP_PUBLIC_URL='https://photos.example.org/some/path')
    assert s.server_url == 'https://photos.example.org'
    assert s.upload_base_url == 'https://photos.example.org:4617/phone/v1/uploads/'
    again = _settings(
        monkeypatch, OP_PUBLIC_URL='https://photos.example.org:8443', PHONE_UPLOAD_PORT='9000'
    )
    assert again.upload_base_url == 'https://photos.example.org:9000/phone/v1/uploads/'


def test_an_upload_address_set_by_the_person_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(
        monkeypatch,
        OP_PUBLIC_URL='https://photos.example.org',
        OP_PHONE_UPLOAD_PUBLIC_URL='https://up.example.org:4617/',
    )
    assert s.upload_base_url == 'https://up.example.org:4617/phone/v1/uploads/'


def test_an_ipv6_host_keeps_its_brackets(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, OP_PUBLIC_URL='https://[2001:db8::7]:8443')
    assert s.upload_base_url == 'https://[2001:db8::7]:4617/phone/v1/uploads/'


def test_with_no_public_address_both_addresses_are_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _settings(monkeypatch)
    assert s.server_url == 'http://127.0.0.1:5184'
    assert s.upload_base_url == 'http://127.0.0.1:4617/phone/v1/uploads/'


@pytest.mark.parametrize('bad', ['photos.example.org', 'ftp://photos.example.org', 'https://'])
def test_an_address_that_is_not_http_refuses_the_start(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    with pytest.raises(EnvError, match='OP_PUBLIC_URL'):
        _settings(monkeypatch, OP_PUBLIC_URL=bad)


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
    served = devices.as_wire(_row(**kw), NOW, _NONE)
    assert (served.state, served.state_label) == (state, label)
    assert served.device_id == DEVICE
    assert served.last_seen_at.endswith('+00:00') or served.last_seen_at.endswith('Z')


def test_a_phone_seen_a_day_ago_is_still_backed_up() -> None:
    served = devices.as_wire(_row(last_seen_at=NOW - dt.timedelta(days=1)), NOW, _NONE)
    assert served.state == 'backed_up'


# --- the live pass of a phone ----------------------------------------------------------------------


def test_a_running_pass_is_served_with_its_counts() -> None:
    started = NOW - dt.timedelta(minutes=2)
    served = devices.as_wire(
        _row(
            pass_state='running',
            in_flight=3,
            pass_total=12,
            pass_started_at=started,
            last_seen_at=NOW - dt.timedelta(seconds=20),
        ),
        NOW,
        _NONE,
    )
    assert (served.pass_state, served.in_flight, served.pass_total) == ('running', 3, 12)
    assert served.pass_started_at == started.isoformat()


def test_a_running_pass_of_a_phone_silent_for_ten_minutes_is_served_idle() -> None:
    served = devices.as_wire(
        _row(
            pass_state='running',
            in_flight=3,
            pass_total=12,
            pass_started_at=NOW - dt.timedelta(minutes=30),
            last_seen_at=NOW - dt.timedelta(minutes=11),
        ),
        NOW,
        _NONE,
    )
    assert (served.pass_state, served.in_flight, served.pass_total, served.pass_started_at) == (
        'idle',
        0,
        0,
        None,
    )


def test_a_deferred_pass_is_served_as_it_was_reported_however_long_ago() -> None:
    served = devices.as_wire(
        _row(pass_state='deferred', pass_total=9, last_seen_at=NOW - dt.timedelta(hours=3)),
        NOW,
        _NONE,
    )
    assert (served.pass_state, served.pass_total) == ('deferred', 9)


def test_a_device_that_never_reported_a_pass_is_idle() -> None:
    served = devices.as_wire(_row(), NOW, _NONE)
    assert (served.pass_state, served.in_flight, served.pass_total) == ('idle', 0, 0)
    assert served.pass_started_at is None


@pytest.mark.parametrize(
    'bad',
    [
        {'in_flight': 5, 'pass_total': 4, 'pass_state': 'running'},
        {'in_flight': 1, 'pass_total': 1, 'pass_state': 'idle'},
        {'pass_state': 'idle', 'pass_total': 3},
        {'pass_state': 'paused'},
        {'pass_state': 'running', 'in_flight': -1},
        {'pass_state': 'running', 'pass_total': 1_000_001},
    ],
)
def test_a_report_that_contradicts_itself_or_is_out_of_bounds_is_refused(
    bad: dict[str, Any],
) -> None:
    with pytest.raises(
        ValueError, match=r'in_flight|idle|pass_state|less than|greater than|literal'
    ):
        _report(**bad)


@pytest.mark.asyncio
async def test_a_report_stores_the_pass_and_a_bad_start_time_is_refused(calls: _Calls) -> None:
    started = '2026-12-12T20:00:00+00:00'
    await devices.report_device(
        SESSION,
        PROJECT,
        DEVICE,
        _caller(),
        _report(pass_state='running', in_flight=2, pass_total=5, pass_started_at=started),
        now=NOW,
    )
    stored = calls.upserts[0]
    assert (stored['pass_state'], stored['in_flight'], stored['pass_total']) == ('running', 2, 5)
    assert stored['pass_started_at'] == dt.datetime.fromisoformat(started)
    with pytest.raises(RequestRejectedError) as refused:
        await devices.report_device(
            SESSION,
            PROJECT,
            DEVICE,
            _caller(),
            _report(pass_state='running', pass_total=1, pass_started_at='2026-12-12T20:00:00'),
            now=NOW,
        )
    assert refused.value.status_code == 422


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
        self.stored: dict[uuid.UUID, repo.DeviceRow] = {}


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    seen = _Calls()
    stored = seen.stored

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


def _forget_client(caller: devices.DeviceCaller, port: _Port) -> TestClient:
    app = FastAPI()
    app.include_router(phone_router.router)
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.dependency_overrides[phone_router.require_phone_library] = lambda: None
    app.dependency_overrides[phone_router.device_caller] = lambda: caller
    app.dependency_overrides[phone_router.credential_port] = lambda: port
    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app)


@pytest.mark.parametrize(
    ('query', 'ended'), [('', [KEY]), ('?keep_key=false', [KEY]), ('?keep_key=true', [])]
)
def test_the_key_ends_unless_the_phone_asks_to_keep_it(
    calls: _Calls, monkeypatch: pytest.MonkeyPatch, query: str, ended: list[uuid.UUID]
) -> None:
    monkeypatch.setattr(phone_router, 'current_project_id', lambda: PROJECT)
    calls.stored[uuid.UUID(DEVICE)] = _row(device_id=uuid.UUID(DEVICE), credential_ref=KEY)
    port = _Port(calls.order)

    answer = _forget_client(_caller(KEY), port).delete(f'/library/phone/devices/{DEVICE}{query}')

    assert answer.status_code == 200
    assert answer.json()['device_id'] == DEVICE
    assert port.revoked == ended
    assert calls.deleted == [uuid.UUID(DEVICE)]
    assert port.audited == [uuid.UUID(DEVICE)]


@pytest.mark.parametrize('who', [None, uuid.uuid4()], ids=['browser session', 'another key'])
def test_only_the_phones_own_key_may_ask_to_keep_it(
    calls: _Calls, monkeypatch: pytest.MonkeyPatch, who: uuid.UUID | None
) -> None:
    monkeypatch.setattr(phone_router, 'current_project_id', lambda: PROJECT)
    calls.stored[uuid.UUID(DEVICE)] = _row(device_id=uuid.UUID(DEVICE), credential_ref=KEY)
    port = _Port(calls.order)

    answer = _forget_client(_caller(who), port).delete(
        f'/library/phone/devices/{DEVICE}?keep_key=true'
    )

    assert answer.status_code == 404
    assert answer.json()['detail']['error'] == 'device_not_found'
    assert (port.revoked, port.audited, calls.deleted, calls.order) == ([], [], [], [])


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
async def test_the_list_serves_the_sentences_of_the_forget_question_and_the_connect_help(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def page(_s: Any, _p: Any, *, after: Any, limit: int) -> list[repo.DeviceRow]:
        return []

    async def zero(*_a: Any) -> int:
        return 0

    monkeypatch.setattr(repo, 'device_page', page)
    monkeypatch.setattr(repo, 'device_count', zero)
    monkeypatch.setattr(repo, 'feed_lag_seconds', zero)
    monkeypatch.setattr(devices, 'project_tx', _tx)
    served = await devices.list_devices(SESSION, PROJECT, cursor=None, limit=2, now=NOW)
    assert served.words.forget_body == words.FORGET_BODY
    assert served.words.connect_help == words.CONNECT_HELP
    assert served.words.connect_copy_help == words.CONNECT_COPY_HELP
    assert 'photos already backed up stay' in served.words.forget_body


@pytest.mark.asyncio
async def test_a_cursor_of_another_list_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.curation.list_cursor import CursorError, encode_cursor

    monkeypatch.setattr(devices, 'project_tx', _tx)
    with pytest.raises(CursorError):
        await devices.list_devices(
            SESSION, PROJECT, cursor=encode_cursor('library_imports', ['x']), limit=2, now=NOW
        )


# --- the presence check and verify -------------------------------------------------------------------

SHA = bytes(range(32))
OTHER_SHA = bytes(reversed(range(32)))


def _wire(n: int) -> str:
    return f'{n:032x}'


class _Front:
    def __init__(self, answers: dict[str, bool | PhotoPathError]) -> None:
        self.answers = answers
        self.asked: list[list[str]] = []

    async def originals_present(
        self, _project_key: int, keys: Sequence[str]
    ) -> list[bool | PhotoPathError]:
        self.asked.append(list(keys))
        return [self.answers[k] for k in keys]


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> dict[uuid.UUID, repo.VerifyRow]:
    """The library holds image ids 1 and 2 (3 is not held); the caller's device is registered."""
    rows: dict[uuid.UUID, repo.VerifyRow] = {
        uuid.UUID(_wire(1)): repo.VerifyRow(SHA, 'store/a.jpg'),
        uuid.UUID(_wire(2)): repo.VerifyRow(SHA, 'store/b.jpg'),
    }

    async def by_id(_s: Any, _p: Any, device_id: uuid.UUID) -> repo.DeviceRow | None:
        return _row(device_id=device_id) if device_id == uuid.UUID(DEVICE) else None

    async def present(_s: Any, _p: Any, ids: list[uuid.UUID]) -> set[uuid.UUID]:
        assert ids == sorted(set(ids))  # one sorted set, however often an id is asked
        return {i for i in ids if i in rows}

    async def verify_rows(
        _s: Any, _p: Any, ids: list[uuid.UUID]
    ) -> dict[uuid.UUID, repo.VerifyRow]:
        return {i: rows[i] for i in ids if i in rows}

    monkeypatch.setattr(repo, 'device_by_id', by_id)
    monkeypatch.setattr(repo, 'present_image_ids', present)
    monkeypatch.setattr(repo, 'verify_rows', verify_rows)
    monkeypatch.setattr(backup, 'project_tx', _tx)
    return rows


def _check_body(*ids: str) -> BackupCheckRequest:
    return BackupCheckRequest(
        device_id=DEVICE,
        items=[CheckItem(ref=f'r{n}', image_id=i) for n, i in enumerate(ids)],
    )


def _verify_body(*items: tuple[str, bytes]) -> VerifyRequest:
    return VerifyRequest(
        device_id=DEVICE,
        items=[
            VerifyItem(ref=f'r{n}', image_id=i, sha256=sha.hex())
            for n, (i, sha) in enumerate(items)
        ],
    )


@pytest.mark.asyncio
async def test_presence_answers_in_the_order_asked_and_names_a_bad_id_absent(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    answered = await backup.check(
        SESSION, PROJECT, _caller(), _check_body(_wire(2), _wire(3), 'nonsense', _wire(1), _wire(2))
    )
    assert [(i.ref, i.state) for i in answered.items] == [
        ('r0', 'present'),
        ('r1', 'absent'),
        ('r2', 'absent'),
        ('r3', 'present'),
        ('r4', 'present'),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(('key', 'status'), [(uuid.uuid4(), 404), (None, 401)])
async def test_backup_answers_only_the_key_the_device_registered_with(
    held: dict[uuid.UUID, repo.VerifyRow], key: uuid.UUID | None, status: int
) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await backup.check(SESSION, PROJECT, _caller(key), _check_body(_wire(1)))
    assert refused.value.status_code == status
    with pytest.raises(RequestRejectedError):
        await backup.verify(
            SESSION, PROJECT, 7, _caller(key), _verify_body((_wire(1), SHA)), _Front({})
        )


@pytest.mark.asyncio
async def test_a_device_nobody_registered_is_not_found(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    body = _check_body(_wire(1)).model_copy(update={'device_id': str(uuid.uuid4())})
    with pytest.raises(RequestRejectedError) as refused:
        await backup.check(SESSION, PROJECT, _caller(), body)
    assert refused.value.detail['error'] == 'device_not_found'


@pytest.mark.asyncio
async def test_verify_keeps_only_an_equal_sha256_with_the_file_stored(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    held[uuid.UUID(_wire(4))] = repo.VerifyRow(None, 'store/d.jpg')  # not hashed yet
    held[uuid.UUID(_wire(5))] = repo.VerifyRow(SHA, 'store/e.jpg')  # the front refuses its key
    front = _Front(
        {
            'store/a.jpg': True,
            'store/b.jpg': False,
            'store/e.jpg': PhotoPathError('store/e.jpg', 'not_an_original', 'refused'),
        }
    )
    answered = await backup.verify(
        SESSION,
        PROJECT,
        7,
        _caller(),
        _verify_body(
            (_wire(1), SHA),  # kept
            (_wire(2), SHA),  # the store lost the file
            (_wire(3), SHA),  # the library does not hold it
            (_wire(1), OTHER_SHA),  # held, other bytes
            (_wire(4), SHA),  # no SHA-256 to compare
            (_wire(5), SHA),  # the key is not an original of this library
            ('nonsense', SHA),
        ),
        front,
    )
    assert [i.result for i in answered.items] == [
        'kept',
        'not_stored',
        'missing',
        'different',
        'not_stored',
        'not_stored',
        'missing',
    ]
    assert front.asked == [['store/a.jpg', 'store/b.jpg', 'store/e.jpg']]


CLIP_SHA = bytes([7] * 32)


@pytest.mark.asyncio
async def test_a_live_clip_is_verified_against_its_own_bytes_under_its_stills_image_id(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    # the phone verifies a motion clip as (the still's image id, the clip's SHA-256): the still's own SHA-256
    # answered `different` for ever, so the clip was uploaded again at every pass and never freed
    held[uuid.UUID(_wire(7))] = repo.VerifyRow(
        SHA, 'store/still.heic', members=(repo.VerifyFile(CLIP_SHA, 'store/clip.mov'),)
    )
    front = _Front({'store/still.heic': True, 'store/clip.mov': True})
    answered = await backup.verify(
        SESSION,
        PROJECT,
        7,
        _caller(),
        _verify_body((_wire(7), SHA), (_wire(7), CLIP_SHA)),
        front,
    )
    assert [i.result for i in answered.items] == ['kept', 'kept']
    assert front.asked == [['store/clip.mov', 'store/still.heic']]


@pytest.mark.asyncio
async def test_a_clip_that_is_not_the_stored_one_still_answers_different(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    held[uuid.UUID(_wire(7))] = repo.VerifyRow(
        SHA, 'store/still.heic', members=(repo.VerifyFile(CLIP_SHA, 'store/clip.mov'),)
    )
    front = _Front({})
    answered = await backup.verify(
        SESSION, PROJECT, 7, _caller(), _verify_body((_wire(7), OTHER_SHA)), front
    )
    assert [i.result for i in answered.items] == ['different']
    assert front.asked == []


@pytest.mark.asyncio
async def test_a_stored_clip_the_store_lost_is_not_stored_so_the_phone_sends_it_again(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    held[uuid.UUID(_wire(7))] = repo.VerifyRow(
        SHA, 'store/still.heic', members=(repo.VerifyFile(CLIP_SHA, 'store/clip.mov'),)
    )
    answered = await backup.verify(
        SESSION,
        PROJECT,
        7,
        _caller(),
        _verify_body((_wire(7), CLIP_SHA)),
        _Front({'store/clip.mov': False}),
    )
    assert [i.result for i in answered.items] == ['not_stored']


@pytest.mark.asyncio
async def test_a_photo_in_the_trash_is_never_kept_and_the_front_is_not_asked(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    # free-up-space deletes the phone's copy on `kept`; a trash that expires would lose the photo everywhere
    held[uuid.UUID(_wire(6))] = repo.VerifyRow(SHA, 'store/f.jpg', trashed=True)
    front = _Front({'store/a.jpg': True})
    answered = await backup.verify(
        SESSION, PROJECT, 7, _caller(), _verify_body((_wire(6), SHA), (_wire(1), SHA)), front
    )
    assert [i.result for i in answered.items] == ['not_stored', 'kept']
    assert front.asked == [['store/a.jpg']]


@pytest.mark.asyncio
async def test_verify_does_not_ask_the_front_when_nothing_is_equal(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    front = _Front({})
    answered = await backup.verify(
        SESSION, PROJECT, 7, _caller(), _verify_body((_wire(1), OTHER_SHA)), front
    )
    assert [i.result for i in answered.items] == ['different']
    assert front.asked == []


@pytest.mark.asyncio
async def test_two_items_of_one_file_are_asked_once_and_both_answered(
    held: dict[uuid.UUID, repo.VerifyRow],
) -> None:
    front = _Front({'store/a.jpg': True})
    answered = await backup.verify(
        SESSION, PROJECT, 7, _caller(), _verify_body((_wire(1), SHA), (_wire(1), SHA)), front
    )
    assert [i.result for i in answered.items] == ['kept', 'kept']
    assert front.asked == [['store/a.jpg']]


# --- the media gate and its routes ---------------------------------------------------------------------

BODY = bytes(range(256)) * 4  # 1,024 bytes: every offset has a distinct value pattern per 256


class _World:
    """The photos of a fake library: which ids exist and which of them the phone may see."""

    def __init__(self) -> None:
        self.exists = {_wire(1), _wire(2)}
        self.in_view = {_wire(1)}
        self.sent: list[str] = []


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _World:
    w = _World()
    file = tmp_path / 'clip.mp4'
    file.write_bytes(BODY)

    async def find(_s: Any, _p: Any, image_id: str) -> Any:
        if image_id not in w.exists:
            raise RequestRejectedError(404, f'image not found: {image_id}')
        return SimpleNamespace(photo_key=int(image_id, 16))

    async def scope(_s: Any, _p: Any, **_kw: Any) -> str:
        return 'scope'

    async def visible(_s: Any, _scope: Any, keys: list[int]) -> set[int]:
        return {k for k in keys if _wire(k) in w.in_view}

    async def thumbnail(image_id: str, _session: Any, size: int) -> Response:
        w.sent.append(f'thumbnail {image_id} {size}')
        return Response(b'thumb', media_type='image/jpeg')

    async def preview(image_id: str) -> Response:
        w.sent.append(f'preview {image_id}')
        return Response(b'preview', media_type='image/jpeg')

    async def original(image_id: str, _session: Any, max_dim: int | None) -> Response:
        assert max_dim is None  # the stored file, never a re-encode
        w.sent.append(f'original {image_id}')
        return FileResponse(file, media_type='video/mp4')

    async def member(image_id: str, role: str, n: int) -> Response:
        assert n == 0
        w.sent.append(f'member {image_id} {role}')
        return FileResponse(file, media_type='video/quicktime')

    monkeypatch.setattr(media, 'find_photo', find)
    monkeypatch.setattr(media, 'project_tx', _tx)
    monkeypatch.setattr(media.query, 'library_scope', scope)
    monkeypatch.setattr(media.view, 'phone_view_keys', visible)
    monkeypatch.setattr(phone_router.images, 'image_thumbnail', thumbnail)
    monkeypatch.setattr(phone_router.images, 'image_file', original)
    monkeypatch.setattr(phone_router.library_photos, 'get_photo_preview', preview)
    monkeypatch.setattr(phone_router.library_photos, 'get_member_file', member)
    monkeypatch.setattr(phone_router, 'current_project_id', lambda: PROJECT)
    return w


@pytest.fixture
def client(world: _World) -> TestClient:
    app = FastAPI()
    app.include_router(phone_router.router)
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.dependency_overrides[phone_router.require_phone_library] = lambda: None
    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app)


def _url(image_id: str, tail: str) -> str:
    return f'/library/phone/photos/{image_id}/{tail}'


ROUTES = ['thumbnail', 'preview', 'original', 'members/motion', 'members/edited']


@pytest.mark.parametrize('tail', ROUTES)
def test_a_photo_in_view_is_served(client: TestClient, world: _World, tail: str) -> None:
    answered = client.get(_url(_wire(1), tail))
    assert answered.status_code == 200
    assert world.sent


@pytest.mark.parametrize('tail', ROUTES)
def test_a_photo_outside_the_view_is_410_and_nothing_is_sent(
    client: TestClient, world: _World, tail: str
) -> None:
    answered = client.get(_url(_wire(2), tail), headers={'Range': 'bytes=0-9'})
    assert answered.status_code == 410
    assert answered.json()['detail']['error'] == 'photo_withheld'
    assert answered.json()['detail']['message'] == words.REFUSAL_WORDS['photo_withheld']
    assert world.sent == []  # no sender ran, so no byte of the photo was even looked up


@pytest.mark.parametrize('tail', ROUTES)
def test_a_photo_the_library_does_not_hold_is_404(client: TestClient, tail: str) -> None:
    assert client.get(_url(_wire(9), tail)).status_code == 404


@pytest.mark.parametrize('tail', ROUTES)
def test_a_rule_added_after_the_photo_was_fetched_makes_the_next_request_410(
    client: TestClient, world: _World, tail: str
) -> None:
    assert client.get(_url(_wire(1), tail)).status_code == 200
    world.in_view.discard(_wire(1))  # a hide rule of its class or person, a trash, a lock
    assert client.get(_url(_wire(1), tail)).status_code == 410
    world.in_view.add(_wire(1))  # the rule is lifted: served again, nothing was remembered
    assert client.get(_url(_wire(1), tail)).status_code == 200


def test_the_thumbnail_takes_its_size_from_the_query(client: TestClient, world: _World) -> None:
    client.get(_url(_wire(1), 'thumbnail'), params={'size': 128})
    assert world.sent == [f'thumbnail {_wire(1)} 128']
    assert client.get(_url(_wire(1), 'thumbnail'), params={'size': 8}).status_code == 422


def test_a_member_role_the_phone_does_not_use_is_refused(client: TestClient) -> None:
    assert client.get(_url(_wire(1), 'members/raw')).status_code == 422


@pytest.mark.parametrize('tail', ['original', 'members/motion'])
def test_a_range_answer_is_206_with_the_right_bytes(client: TestClient, tail: str) -> None:
    answered = client.get(_url(_wire(1), tail), headers={'Range': 'bytes=100-299'})
    assert answered.status_code == 206
    assert answered.content == BODY[100:300]
    assert answered.headers['content-range'] == f'bytes 100-299/{len(BODY)}'
    assert answered.headers['accept-ranges'] == 'bytes'


@pytest.mark.parametrize('tail', ['original', 'members/motion'])
def test_an_open_ended_and_a_suffix_range_are_served(client: TestClient, tail: str) -> None:
    assert client.get(_url(_wire(1), tail), headers={'Range': 'bytes=1000-'}).content == BODY[1000:]
    assert client.get(_url(_wire(1), tail), headers={'Range': 'bytes=-24'}).content == BODY[-24:]


@pytest.mark.parametrize('tail', ['original', 'members/motion'])
def test_a_range_past_the_end_is_416_with_the_total(client: TestClient, tail: str) -> None:
    answered = client.get(_url(_wire(1), tail), headers={'Range': 'bytes=5000-6000'})
    assert answered.status_code == 416
    assert answered.headers['content-range'] == f'bytes */{len(BODY)}'


def test_several_ranges_are_answered_as_the_first_one_alone(client: TestClient) -> None:
    answered = client.get(_url(_wire(1), 'original'), headers={'Range': 'bytes=0-9,20-29'})
    assert answered.status_code == 206
    assert answered.content == BODY[:10]
    assert not answered.headers['content-type'].startswith('multipart/')


def test_no_range_header_sends_the_whole_file(client: TestClient) -> None:
    answered = client.get(_url(_wire(1), 'original'))
    assert (answered.status_code, answered.content) == (200, BODY)
    assert answered.headers['accept-ranges'] == 'bytes'


PIN = base64.b64encode(bytes(range(32))).decode()


# --- the phone's configuration, the connect code and the import kind ---------------------------------------


@pytest.fixture
def served(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        phone_router,
        'current_project',
        lambda: SimpleNamespace(record=SimpleNamespace(slug='holiday')),
    )
    monkeypatch.setattr(phone_router, 'current_project_id', lambda: uuid.uuid4())
    serve_server_settings(monkeypatch)
    _kept_kinds(monkeypatch, faces_on=True)
    return client


def _kept_kinds(monkeypatch: pytest.MonkeyPatch, *, faces_on: bool) -> None:
    """The library's face switch, as the config route reads it through the hints service."""

    async def kept(_session: object, _project: uuid.UUID) -> frozenset[str]:
        return kept_kinds(faces_on=faces_on)

    monkeypatch.setattr(phone_router.hints, 'kept_kinds', kept)
    monkeypatch.setattr(phone_router, 'project_tx', _tx)


def test_the_config_names_the_upload_address_from_settings_never_from_the_host_header(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.org')
    monkeypatch.delenv('OP_PHONE_UPLOAD_PUBLIC_URL', raising=False)
    monkeypatch.delenv('PHONE_UPLOAD_PORT', raising=False)
    answered = served.get('/library/phone/config', headers={'Host': 'proxy.internal:8080'})
    assert answered.status_code == 200
    assert answered.json()['upload_base_url'] == 'https://photos.example.org:4617/phone/v1/uploads/'


def test_the_config_serves_four_gib_as_the_default_upload_limit(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_PHONE_UPLOAD_MAX_BYTES', raising=False)
    assert served.get('/library/phone/config').json()['upload_max_bytes'] == 4_294_967_296


def test_the_config_serves_the_limits_the_kinds_and_every_refusal_sentence(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_SYNC_PAGE', '250')
    monkeypatch.setenv('OP_PHONE_UPLOAD_MAX_BYTES', '1000000')
    body = served.get('/library/phone/config').json()
    assert body['page_size'] == 250
    assert body['upload_max_bytes'] == 1_000_000
    assert (body['check_max_items'], body['verify_max_items']) == (1000, 500)
    assert body['feed_kinds'] == [
        'photo.v2',
        'album.v1',
        'album_member.v1',
        'shared_album.v1',
        'shared_album_member.v1',
    ]  # chapter 17: photo.v2 replaced photo.v1; the shared-album kinds follow
    assert body['refusals'] == words.REFUSAL_WORDS
    assert body['cache_cap_default_bytes'] > 0


def test_the_config_serves_whether_hints_and_title_drafts_are_taken(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = served.get('/library/phone/config').json()
    assert (body['hints'], body['title_drafts']) == (True, True)  # the server's own defaults
    monkeypatch.setenv('OP_PHONE_HINTS', 'true')  # the environment is not read any more
    serve_server_settings(
        monkeypatch, ServerSettings(phones=PhoneSection(hints=False, title_drafts=False))
    )
    body = served.get('/library/phone/config').json()
    assert (body['hints'], body['title_drafts']) == (False, False)


def test_the_config_names_only_the_hint_kinds_the_library_keeps(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert served.get('/library/phone/config').json()['hint_kinds'] == [
        'text',
        'labels',
        'quality',
        'aesthetics',
    ]
    _kept_kinds(monkeypatch, faces_on=False)  # the face switch is off: the server drops `quality`
    assert served.get('/library/phone/config').json()['hint_kinds'] == [
        'text',
        'labels',
        'aesthetics',
    ]
    serve_server_settings(monkeypatch, ServerSettings(phones=PhoneSection(hints=False)))  # no kind
    assert served.get('/library/phone/config').json()['hint_kinds'] == []


def test_the_connect_payload_is_the_address_and_the_library_and_nothing_else(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.org:8443/ignored/path')
    monkeypatch.delenv('OP_TLS_LOCAL_CA', raising=False)
    body = served.get('/library/phone/connect', headers={'Host': 'proxy.internal'}).json()
    assert body == {
        'server_url': 'https://photos.example.org:8443',
        'library': 'holiday',
        'local_ca': None,
        'pin': None,
    }


def test_a_local_ca_install_serves_the_certificate_address_and_the_steps_of_each_phone(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://192.0.2.20:5185')
    monkeypatch.setenv('OP_TLS_LOCAL_CA', 'true')
    monkeypatch.setenv('OP_TLS_PIN_SHA256', PIN)
    body = served.get('/library/phone/connect', headers={'Host': 'proxy.internal'}).json()
    assert body['server_url'] == 'https://192.0.2.20:5185'
    assert body['pin'] == PIN
    assert body['local_ca'] == {
        'ca_url': 'https://192.0.2.20:5185/trust/ca.pem',
        'title': words.LOCAL_CA_TITLE,
        'intro': words.LOCAL_CA_INTRO,
        'ios_steps': list(words.LOCAL_CA_IOS_STEPS),
        'android_steps': list(words.LOCAL_CA_ANDROID_STEPS),
    }


def test_a_pin_is_served_only_while_the_install_uses_its_own_authority(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://192.0.2.20:5185')
    monkeypatch.setenv('OP_TLS_PIN_SHA256', PIN)
    monkeypatch.delenv('OP_TLS_LOCAL_CA', raising=False)
    assert (
        served.get('/library/phone/connect').json()['pin'] is None
    )  # a system-trusted certificate needs none
    monkeypatch.setenv('OP_TLS_LOCAL_CA', 'true')
    monkeypatch.setenv('OP_TLS_PIN_SHA256', '')
    assert served.get('/library/phone/connect').json()['pin'] is None


@pytest.mark.parametrize('bad', ['not base64!', 'AAAA', base64.b64encode(b'x' * 31).decode()])
def test_a_pin_that_is_not_a_sha256_is_refused_at_the_setting(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setenv('OP_TLS_LOCAL_CA', 'true')
    monkeypatch.setenv('OP_TLS_PIN_SHA256', bad)
    with pytest.raises(EnvError):
        PhoneSettings.from_env()


def test_the_local_ca_steps_name_the_menus_apple_documents() -> None:
    assert any('Certificate Trust Settings' in step for step in words.LOCAL_CA_IOS_STEPS)
    assert any('Enable full trust' in step for step in words.LOCAL_CA_IOS_STEPS)


def test_every_import_source_the_wire_accepts_has_a_served_label() -> None:
    from typing import get_args

    from src.domain import import_words
    from src.schemas.curation.library_tidy import ImportSource

    assert set(get_args(ImportSource)) == set(import_words.SOURCE_LABELS)
    assert import_words.SOURCE_LABELS['phone'] == 'Phone'


def test_a_phone_batch_claims_as_the_phone_import_actor() -> None:
    from src.domain import claim_builders_library_import as build

    assert build.import_actor('phone') == 'import:phone'


# --- what the server holds of a phone's uploads: verify, the presence check, the device row ------------------

UPLOAD_SHA = bytes([9] * 32)


def _upload(state: str, sha: bytes = UPLOAD_SHA, **changed: Any) -> uploads.UploadRow:
    values: dict[str, Any] = {
        'upload_key': 1,
        'device_key': 7,
        'role': 'original',
        'content_sha256': sha,
        'imohash': 'a' * 32,
        'size_bytes': 10,
        'kept_key': 'store/u.jpg',
        'extension': '',
        'image_id': uuid.UUID(_wire(30)),
        'of_image_id': None,
        'local_ref': 'ref',
        'client_name': None,
        'state': state,
        'due_at': NOW,
        'job_id': None,
        'crashes': 0,
        'last_error_code': None,
        'last_error_message': None,
        'created_at': NOW,
        'updated_at': NOW,
    }
    values.update(changed)
    return uploads.UploadRow(**values)


@pytest.mark.asyncio
async def test_bytes_no_photo_holds_but_a_live_upload_does_are_processing_and_asked_again_soon(
    held: dict[uuid.UUID, repo.VerifyRow], accepted: _Accepted
) -> None:
    for state in ('queued', 'waiting', 'processing'):
        accepted.rows = {UPLOAD_SHA: [_upload(state)]}
        answered = await backup.verify(
            SESSION, PROJECT, 7, _caller(), _verify_body((_wire(30), UPLOAD_SHA)), _Front({})
        )
        (item,) = answered.items
        assert (item.result, item.reason) == ('processing', None), state
        assert answered.recheck_after_s == phone_processing.RECHECK_MOVING_S


@pytest.mark.asyncio
async def test_an_upload_held_up_says_why_and_is_asked_again_later(
    held: dict[uuid.UUID, repo.VerifyRow], accepted: _Accepted
) -> None:
    accepted.rows = {
        UPLOAD_SHA: [_upload('queued', last_error_message='The engine is not running.')]
    }
    answered = await backup.verify(
        SESSION, PROJECT, 7, _caller(), _verify_body((_wire(30), UPLOAD_SHA)), _Front({})
    )
    (item,) = answered.items
    assert (item.result, item.reason) == ('processing', 'The engine is not running.')
    assert answered.recheck_after_s == phone_processing.RECHECK_HELD_S


@pytest.mark.asyncio
async def test_an_upload_the_server_could_not_store_is_not_stored_with_its_sentence(
    held: dict[uuid.UUID, repo.VerifyRow], accepted: _Accepted
) -> None:
    accepted.rows = {
        UPLOAD_SHA: [
            _upload('failed', last_error_code='format_undetected', last_error_message='Unreadable.')
        ]
    }
    answered = await backup.verify(
        SESSION, PROJECT, 7, _caller(), _verify_body((_wire(30), UPLOAD_SHA)), _Front({})
    )
    (item,) = answered.items
    assert (item.result, item.reason) == ('not_stored', 'Unreadable.')
    assert answered.recheck_after_s is None


@pytest.mark.asyncio
async def test_a_live_clip_of_a_stored_still_is_processing_not_different(
    held: dict[uuid.UUID, repo.VerifyRow], accepted: _Accepted
) -> None:
    held[uuid.UUID(_wire(7))] = repo.VerifyRow(SHA, 'store/still.heic')
    accepted.rows = {CLIP_SHA: [_upload('queued', CLIP_SHA, role='motion', image_id=None)]}
    front = _Front({'store/still.heic': True})
    answered = await backup.verify(
        SESSION,
        PROJECT,
        7,
        _caller(),
        _verify_body((_wire(7), SHA), (_wire(7), CLIP_SHA), (_wire(7), OTHER_SHA)),
        front,
    )
    assert [i.result for i in answered.items] == ['kept', 'processing', 'different']


@pytest.mark.asyncio
async def test_verify_reads_the_accepted_uploads_once_for_every_item_no_photo_matched(
    held: dict[uuid.UUID, repo.VerifyRow], accepted: _Accepted
) -> None:
    front = _Front({'store/a.jpg': True})
    await backup.verify(
        SESSION,
        PROJECT,
        7,
        _caller(),
        _verify_body(
            (_wire(1), SHA), (_wire(3), UPLOAD_SHA), (_wire(4), UPLOAD_SHA), (_wire(3), OTHER_SHA)
        ),
        front,
    )
    assert accepted.asked == [sorted({UPLOAD_SHA, OTHER_SHA})]


@pytest.mark.asyncio
async def test_nothing_processing_means_no_recheck(
    held: dict[uuid.UUID, repo.VerifyRow], accepted: _Accepted
) -> None:
    answered = await backup.verify(
        SESSION,
        PROJECT,
        7,
        _caller(),
        _verify_body((_wire(1), SHA), (_wire(3), SHA)),
        _Front({'store/a.jpg': True}),
    )
    assert [i.result for i in answered.items] == ['kept', 'missing']
    assert answered.recheck_after_s is None


@pytest.mark.asyncio
async def test_the_presence_check_counts_an_accepted_original_as_present(
    held: dict[uuid.UUID, repo.VerifyRow], accepted: _Accepted
) -> None:
    accepted.live = {uuid.UUID(_wire(3))}
    answered = await backup.check(
        SESSION, PROJECT, _caller(), _check_body(_wire(1), _wire(3), _wire(4))
    )
    assert [i.state for i in answered.items] == ['present', 'present', 'absent']
    assert accepted.live_asked == [
        sorted({uuid.UUID(_wire(1)), uuid.UUID(_wire(3)), uuid.UUID(_wire(4))})
    ]


@pytest.mark.parametrize(
    ('row', 'summary', 'state'),
    [
        ({}, {'processing': 2}, 'processing'),
        ({'waiting': 3}, {'processing': 2}, 'waiting'),
        ({}, {'not_stored': 1}, 'failing'),
        ({'waiting': 3}, {'not_stored': 1, 'processing': 2}, 'failing'),
        (
            {'last_seen_at': NOW - dt.timedelta(days=9)},
            {'processing': 2, 'not_stored': 1},
            'not_seen',
        ),
    ],
)
def test_the_state_of_a_device_counts_what_the_server_holds_of_its_uploads(
    row: dict[str, Any], summary: dict[str, Any], state: str
) -> None:
    served = devices.as_wire(_row(**row), NOW, uploads.DeviceUploads(**summary))
    assert served.state == state
    if state == 'processing':
        assert served.state_label == 'Processing on the server'


def test_the_device_row_serves_the_counts_and_the_notes_of_the_server() -> None:
    served = devices.as_wire(
        _row(),
        NOW,
        uploads.DeviceUploads(
            processing=4, processing_note='engine down', not_stored=1, not_stored_note='unreadable'
        ),
    )
    assert (served.processing, served.processing_note) == (4, 'engine down')
    assert (served.not_stored, served.not_stored_note) == (1, 'unreadable')
    quiet = devices.as_wire(_row(), NOW, _NONE)
    assert (quiet.processing, quiet.processing_note, quiet.not_stored, quiet.not_stored_note) == (
        0,
        None,
        0,
        None,
    )


@pytest.mark.asyncio
async def test_the_list_reads_the_uploads_of_the_whole_page_in_one_call(
    monkeypatch: pytest.MonkeyPatch, accepted: _Accepted
) -> None:
    rows = [_row(device_key=k, last_seen_at=NOW - dt.timedelta(minutes=k)) for k in (3, 2, 1)]

    async def page(_s: Any, _p: Any, *, after: Any, limit: int) -> list[repo.DeviceRow]:
        return rows

    async def zero(*_a: Any) -> int:
        return 0

    monkeypatch.setattr(repo, 'device_page', page)
    monkeypatch.setattr(repo, 'device_count', zero)
    monkeypatch.setattr(repo, 'feed_lag_seconds', zero)
    monkeypatch.setattr(devices, 'project_tx', _tx)
    accepted.by_device = {2: uploads.DeviceUploads(processing=5, processing_note='busy')}

    served = await devices.list_devices(SESSION, PROJECT, cursor=None, limit=2, now=NOW)

    assert accepted.summaries_asked == [[3, 2]], (
        'one read for the page, not for the row that is cut off'
    )
    assert [(d.processing, d.processing_note) for d in served.devices] == [(0, None), (5, 'busy')]


@pytest.mark.asyncio
async def test_forgetting_a_phone_deletes_its_failed_uploads_with_it_and_keeps_the_live_ones(
    calls: _Calls, accepted: _Accepted
) -> None:
    await devices.report_device(SESSION, PROJECT, DEVICE, _caller(), _report(), now=NOW)
    await devices.forget_device(
        SESSION, PROJECT, DEVICE, _caller(None), _Port(calls.order), now=NOW
    )
    assert accepted.failed_deleted == [7]


@pytest.mark.asyncio
async def test_a_phones_report_is_answered_with_what_the_server_holds_of_it(
    calls: _Calls, accepted: _Accepted
) -> None:
    accepted.by_device = {7: uploads.DeviceUploads(processing=2)}
    served = await devices.report_device(SESSION, PROJECT, DEVICE, _caller(), _report(), now=NOW)
    assert accepted.summaries_asked == [[7]]
    assert (served.processing, served.state) == (2, 'processing')

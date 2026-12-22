"""Connecting a CalDAV account: the password sealed before the server is called, the calendars listed switched
off, a second connection with the same server and user a reconnect, every refusal a word, and the route that
never echoes the password. The server is the recorded one of ``_caldav_fakes``; the database is replaced."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import uuid
from types import SimpleNamespace
from typing import Any, get_args

import pytest
from _caldav_fakes import FAMILY, PASSWORD, SERVER, USER, DavWorld, ics
from _calendar_fakes import NO_SESSION, PROJECT, FakeTx, secrets_folder
from _route_helpers import api_routes
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from src.core.exceptions import RequestRejectedError
from src.db.repos.library_calendar import AccountRow
from src.main import app
from src.routers.curation import library_calendar as routes
from src.schemas.curation.library_calendar import CaldavRequest
from src.services.library.calendar import caldav_accounts, client_keys as calendar_keys


class Repos:
    """The CalDAV account statements and the calendar repository's account reads over dicts."""

    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, AccountRow] = {}
        self.secrets: dict[int, tuple[bytes, str]] = {}
        self.subjects: dict[int, str] = {}
        self.sources: dict[int, list[Any]] = {}
        self.full = False
        self.tx = FakeTx()
        self.open_during_server_call: list[bool] = []

    async def count_accounts(self, session: Any, project: uuid.UUID) -> int:
        return 20 if self.full else len(self.rows)

    async def find_by_subject(
        self, session: Any, project: uuid.UUID, subject: str
    ) -> AccountRow | None:
        for row in self.rows.values():
            if self.subjects[row.account_key] == subject:
                return row
        return None

    async def create_account(self, session: Any, project: uuid.UUID, **values: Any) -> AccountRow:
        key = len(self.rows) + 1
        row = AccountRow(
            key, uuid.uuid4(), 'caldav', values['display_name'], 'active', None, None, 0, None
        )
        self.rows[row.account_id] = row
        self.secrets[key] = (values['ciphertext'], values['key_id'])
        self.subjects[key] = values['subject']
        return row

    async def replace_secret(
        self, session: Any, project: uuid.UUID, account_key: int, **values: Any
    ) -> None:
        row = next(r for r in self.rows.values() if r.account_key == account_key)
        self.rows[row.account_id] = dataclasses.replace(
            row, display_name=values['display_name'], status='active', last_error=None
        )
        self.secrets[account_key] = (values['ciphertext'], values['key_id'])

    async def upsert_sources(
        self, session: Any, project: uuid.UUID, account_key: int, calendars: Any
    ) -> None:
        self.sources.setdefault(account_key, [])
        known = {c.external_id for c in self.sources[account_key]}
        self.sources[account_key] += [c for c in calendars if c.external_id not in known]

    async def get_account(
        self, session: Any, project: uuid.UUID, account_id: uuid.UUID
    ) -> AccountRow | None:
        return self.rows.get(account_id)

    async def secret_of(
        self, session: Any, project: uuid.UUID, account_key: int
    ) -> tuple[bytes | None, str | None]:
        return self.secrets.get(account_key, (None, None))


@pytest.fixture
def world(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[Repos, DavWorld]:
    secrets_folder(tmp_path, monkeypatch)
    repos = Repos()
    dav = DavWorld().install(monkeypatch)
    dav.family.put('a.ics', ics('uid-a', 'Dinner'))
    for name in ('repo', 'caldav_repo'):
        monkeypatch.setattr(caldav_accounts, name, repos)
    monkeypatch.setattr(caldav_accounts, 'project_tx', repos.tx)

    original = dav.handle

    def handle(request: Any) -> Any:
        repos.open_during_server_call.append(repos.tx.open)
        return original(request)

    monkeypatch.setattr(dav, 'handle', handle)
    return repos, dav


def _body(**over: str) -> CaldavRequest:
    return CaldavRequest.model_validate(
        {'server_url': SERVER, 'username': USER, 'password': PASSWORD, **over}
    )


def _connect(body: CaldavRequest | None = None) -> Any:
    return asyncio.run(caldav_accounts.connect(NO_SESSION, PROJECT, body or _body()))


def _refused(body: CaldavRequest | None = None) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as raised:
        _connect(body)
    return raised.value


def test_a_connection_makes_an_account_with_the_servers_calendars_switched_off(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, _ = world
    account = _connect()
    assert (account.provider, account.status) == ('caldav', 'active')
    assert account.display_name == 'anna @ dav.example.org'
    (row,) = repos.rows.values()
    assert [(c.external_id, c.title) for c in repos.sources[row.account_key]] == [
        (FAMILY, 'Family')
    ]


def test_the_connection_is_sealed_and_holds_the_password_only_inside_the_seal(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, _ = world
    _connect()
    (key,) = repos.secrets
    ciphertext, key_id = repos.secrets[key]
    assert key_id
    assert PASSWORD.encode() not in ciphertext
    opened = json.loads(calendar_keys.unseal(ciphertext))
    assert opened == {'server_url': SERVER, 'username': USER, 'password': PASSWORD}


def test_the_answer_and_the_account_row_never_carry_the_password(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, _ = world
    account = _connect()
    assert PASSWORD not in account.model_dump_json()
    assert PASSWORD not in repr(repos.rows)
    assert not [f for f in type(account).model_fields if 'password' in f or 'secret' in f]


def test_no_database_transaction_is_open_while_the_server_is_called(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, _ = world
    _connect()
    assert repos.open_during_server_call
    assert not any(repos.open_during_server_call)


def test_the_same_server_and_user_again_replaces_the_secret_of_the_same_account(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, dav = world
    first = _connect()
    (key,) = repos.secrets
    before = repos.secrets[key]
    dav.password = 'the-new-app-password'
    again = _connect(_body(password='the-new-app-password'))
    assert again.account_id == first.account_id
    assert len(repos.rows) == 1
    assert repos.secrets[key] != before
    assert json.loads(calendar_keys.unseal(repos.secrets[key][0]))['password'] == (
        'the-new-app-password'
    )


def test_another_user_on_the_same_server_is_another_account(world: tuple[Repos, DavWorld]) -> None:
    repos, dav = world
    _connect()
    dav.user = 'ben'
    _connect(_body(username='ben'))
    assert len(repos.rows) == 2
    assert len({c for c, _ in repos.secrets.values()}) == 2


def test_a_refused_password_is_422_and_stores_nothing(world: tuple[Repos, DavWorld]) -> None:
    repos, dav = world
    dav.password = 'something-else'
    refused = _refused()
    assert (refused.status_code, refused.detail['error']) == (422, 'caldav_auth_failed')
    assert repos.rows == {}
    assert PASSWORD not in json.dumps(refused.detail)


def test_a_server_that_does_not_answer_is_502(world: tuple[Repos, DavWorld]) -> None:
    repos, dav = world
    dav.unreachable = True
    refused = _refused()
    assert (refused.status_code, refused.detail['error']) == (502, 'caldav_unreachable')
    assert repos.rows == {}


def test_a_server_with_no_calendar_of_entries_is_502_caldav_refused(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, dav = world
    dav.calendars.remove(dav.family)
    refused = _refused()
    assert (refused.status_code, refused.detail['error']) == (502, 'caldav_refused')
    assert repos.rows == {}


@pytest.mark.parametrize(
    'url',
    [
        'http://dav.example.org/dav/',
        'https://inside.example.org/dav/',
        'https://meta.example.org/',
        'https://localhost/dav/',
        'https://user:pw@dav.example.org/dav/',
    ],
)
def test_an_address_that_is_not_public_https_is_422_and_no_request_is_made(
    world: tuple[Repos, DavWorld], url: str
) -> None:
    repos, dav = world
    refused = _refused(_body(server_url=url))
    assert (refused.status_code, refused.detail['error']) == (422, 'calendar_url_denied')
    assert dav.calls == []
    assert repos.rows == {}


def test_a_full_library_takes_no_more_and_the_server_is_not_asked(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, dav = world
    repos.full = True
    refused = _refused()
    assert (refused.status_code, refused.detail['error']) == (409, 'calendar_account_limit')
    assert dav.calls == []


def test_a_known_account_is_reconnected_even_when_the_library_is_full(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, _ = world
    first = _connect()
    repos.full = True
    assert _connect().account_id == first.account_id


def test_a_missing_token_key_is_503_before_the_server_is_called(
    world: tuple[Repos, DavWorld], monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, dav = world

    def no_key(secret: str) -> Any:
        raise calendar_keys.TokenKeyError('no key')

    monkeypatch.setattr(calendar_keys, 'seal', no_key)
    refused = _refused()
    assert (refused.status_code, refused.detail['error']) == (503, 'calendar_secrets_unavailable')
    assert dav.calls == []
    assert repos.rows == {}


def _read(account_id: str) -> Any:
    return asyncio.run(caldav_accounts.connection(NO_SESSION, PROJECT, account_id))


def test_the_stored_connection_reads_back_the_server_and_user_name_never_the_password(
    world: tuple[Repos, DavWorld],
) -> None:
    account = _connect()
    found = _read(account.account_id)
    assert (found.server_url, found.username) == (SERVER, USER)
    assert PASSWORD not in found.model_dump_json()


def test_only_a_caldav_account_with_a_readable_connection_has_one_to_show(
    world: tuple[Repos, DavWorld],
) -> None:
    repos, _ = world
    account = _connect()
    (key,) = repos.secrets
    sealed = repos.secrets[key]

    def refused(account_id: str) -> int:
        with pytest.raises(RequestRejectedError) as raised:
            _read(account_id)
        return raised.value.status_code

    assert refused(str(uuid.uuid4())) == 404
    repos.secrets[key] = (b'not a sealed text', sealed[1])
    assert refused(account.account_id) == 404
    del repos.secrets[key]
    assert refused(account.account_id) == 404
    repos.secrets[key] = sealed
    (row,) = repos.rows.values()
    repos.rows[row.account_id] = dataclasses.replace(row, provider='google')
    assert refused(account.account_id) == 404


def test_the_stored_connection_answers_503_without_the_token_key(
    world: tuple[Repos, DavWorld], monkeypatch: pytest.MonkeyPatch
) -> None:
    account = _connect()

    def no_key(*_: Any) -> None:
        raise calendar_keys.TokenKeyError('no calendar token key')

    monkeypatch.setattr(calendar_keys, 'unseal', no_key)
    with pytest.raises(RequestRejectedError) as refused:
        _read(account.account_id)
    assert (refused.value.status_code, refused.value.detail['error']) == (
        503,
        'calendar_secrets_unavailable',
    )


# --- the route -----------------------------------------------------------------------------------


def test_the_route_is_mounted_and_never_echoes_a_body_it_cannot_parse() -> None:
    (route,) = [
        r.original_route
        for r in api_routes(app)
        if r.path == '/curation/projects/{project}/library/calendar/accounts/caldav'
    ]
    assert set(route.methods) == {'POST'}
    assert isinstance(route, routes._NoEchoRoute)
    assert route.status_code == 201


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, list[CaldavRequest]]:
    seen: list[CaldavRequest] = []
    shown = SimpleNamespace(
        account_id='a', provider='caldav', display_name='x', status='active',
        last_sync_at=None, last_error=None, sources_enabled=0, n_events=0, n_matches=0,
    )  # fmt: skip

    async def connect(session: Any, project: Any, body: CaldavRequest) -> Any:
        seen.append(body)
        return shown

    monkeypatch.setattr(routes, 'caldav_accounts', SimpleNamespace(connect=connect))
    monkeypatch.setattr(routes, 'current_project_id', lambda: PROJECT)
    bare, small = FastAPI(), APIRouter()
    small.add_api_route(
        '/caldav',
        routes.add_caldav_account,
        methods=['POST'],
        status_code=201,
        route_class_override=routes._NoEchoRoute,
    )
    bare.include_router(small)
    bare.dependency_overrides[get_args(routes.DbSessionDep)[1].dependency] = lambda: None
    return TestClient(bare), seen


def test_a_valid_body_reaches_the_service_with_the_password_hidden(
    client: tuple[TestClient, list[CaldavRequest]],
) -> None:
    http, seen = client
    answer = http.post(
        '/caldav', json={'server_url': SERVER, 'username': USER, 'password': PASSWORD}
    )
    assert answer.status_code == 201
    assert PASSWORD not in answer.text
    assert [b.password.get_secret_value() for b in seen] == [PASSWORD]
    assert PASSWORD not in repr(seen)


def test_a_bad_body_is_422_and_never_echoes_the_password(
    client: tuple[TestClient, list[CaldavRequest]],
) -> None:
    http, seen = client
    wrong = http.post('/caldav', json={'server_url': SERVER, 'username': '', 'password': PASSWORD})
    assert wrong.status_code == 422
    assert PASSWORD not in wrong.text
    extra = http.post(
        '/caldav',
        json={'server_url': SERVER, 'username': USER, 'password': PASSWORD, 'note': PASSWORD},
    )
    assert extra.status_code == 422
    assert PASSWORD not in extra.text
    assert seen == []


def test_the_stored_connection_route_is_a_read_of_one_account() -> None:
    (route,) = [
        r.original_route
        for r in api_routes(app)
        if r.path == '/curation/projects/{project}/library/calendar/accounts/{account_id}/caldav'
    ]
    assert set(route.methods) == {'GET'}

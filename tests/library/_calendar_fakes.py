"""Fakes for the calendar tests: Google's endpoints, Valkey and the account rows. No network is used.

``GoogleWorld`` replaces ``requests.Session.request``, the one door every call of ``google-auth``,
``google-auth-oauthlib`` and ``requests`` goes through, so the libraries run for real (PKCE, the
token request, the token refresh, the paging) against recorded answers; a request to an address the
world does not know fails the test. ``FakeValkey`` keeps what ``SET ... EX`` and ``GETDEL`` do.
``FakeRepo`` is the account repository over a dict, and ``FakeTx`` records whether a database
transaction is open, so a test can prove none is held while Google is called.
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs

import requests
from cryptography.fernet import Fernet

from src.db.repos.library_calendar import AccountRow, Counts


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    import pytest

    from src.domain.calendar_remote import RemoteCalendar

NO_SESSION: Any = None
"""The fakes ignore the session: the repository is replaced."""
SLUG = 'memories'
PROJECT = uuid.UUID('11111111-2222-4333-8444-555555555555')
REFRESH_TOKEN = '1//0gREFRESH-TOKEN-CANARY-9Q'
ACCESS_TOKEN = 'ya29.ACCESS-TOKEN-CANARY-9Q'
CODE = '4/0AUTH-CODE-CANARY-9Q'
SCOPE_LIST = 'https://www.googleapis.com/auth/calendar.calendarlist.readonly'
SCOPE_EVENTS = 'https://www.googleapis.com/auth/calendar.events.readonly'
BOTH = f'{SCOPE_LIST} {SCOPE_EVENTS}'
TOKEN_URL = 'https://oauth2.googleapis.com/token'
REVOKE_URL = 'https://oauth2.googleapis.com/revoke'
LIST_URL = 'https://www.googleapis.com/calendar/v3/users/me/calendarList'
CANARIES = (REFRESH_TOKEN, ACCESS_TOKEN, CODE)


def secrets_folder(folder: Path, monkeypatch: pytest.MonkeyPatch, *, client: bool = True) -> bytes:
    """A library secrets folder with one token key (returned) and, unless ``client`` is false, a client."""
    key = Fernet.generate_key()
    (folder / 'token_key').write_bytes(key + b'\n')
    if client:
        (folder / 'google_oauth_client.json').write_text(
            json.dumps(
                {
                    'installed': {
                        'client_id': 'abc.apps.googleusercontent.com',
                        'client_secret': 'desktop-secret',
                        'auth_uri': 'https://accounts.google.com/o/oauth2/auth',
                        'token_uri': TOKEN_URL,
                    }
                }
            )
        )
    monkeypatch.setenv('OP_LIBRARY_SECRETS_DIR', str(folder))
    monkeypatch.delenv('OP_CROPWRIGHT_PORT', raising=False)
    return key


def response(status: int, body: dict[str, Any] | None = None) -> requests.Response:
    made = requests.Response()
    made.status_code = status
    made._content = json.dumps(body if body is not None else {}).encode()
    made.headers['Content-Type'] = 'application/json'
    made.encoding = 'utf-8'
    return made


@dataclasses.dataclass
class Call:
    method: str
    url: str
    form: dict[str, str]
    params: dict[str, Any]
    timeout: Any


class GoogleWorld:
    """Google's token, revoke and calendar-list endpoints, recorded."""

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.granted = BOTH
        self.refresh_token: str | None = REFRESH_TOKEN
        self.calendars: list[dict[str, Any]] = [
            {
                'id': 'anna@example.org',
                'summary': 'Anna',
                'primary': True,
                'timeZone': 'Europe/Lisbon',
            },
            {'id': 'family@group.calendar.google.com', 'summary': 'Family', 'timeZone': 'UTC'},
        ]
        self.revoked: list[str] = []
        self.token_error: str | None = None
        self.on_call: Callable[[Call], None] | None = None
        self.revoke_status = 200
        self.revoke_body: dict[str, Any] | None = None
        self.unreachable = False

    def install(self, monkeypatch: pytest.MonkeyPatch) -> GoogleWorld:
        world = self

        def request(_session: Any, method: str, url: str, **kwargs: Any) -> requests.Response:
            answer = world.handle(method, url, kwargs)
            answer.url = url
            answer.request = requests.Request(method, url).prepare()
            return answer

        monkeypatch.setattr(requests.Session, 'request', request)
        return self

    def urls(self) -> list[str]:
        return [c.url for c in self.calls]

    def handle(self, method: str, url: str, kwargs: dict[str, Any]) -> requests.Response:
        body = kwargs.get('data') or kwargs.get('body') or ''
        if isinstance(body, dict):
            form = {k: str(v) for k, v in body.items()}
        else:
            text = body.decode() if isinstance(body, bytes) else str(body)
            form = {k: v[0] for k, v in parse_qs(text).items()}
        call = Call(
            method,
            url.split('?', maxsplit=1)[0],
            form,
            dict(kwargs.get('params') or {}),
            kwargs.get('timeout'),
        )
        self.calls.append(call)
        if self.on_call is not None:
            self.on_call(call)
        if call.url == TOKEN_URL:
            return self._token(call)
        if self.unreachable:
            raise requests.ConnectionError('the network is down')
        if call.url == REVOKE_URL:
            self.revoked.append(call.form['token'])
            return response(self.revoke_status, self.revoke_body)
        if call.url == LIST_URL:
            return response(200, {'items': self.calendars})
        raise AssertionError(f'the test would have called {method} {url}')

    def _token(self, call: Call) -> requests.Response:
        if self.token_error:
            return response(400, {'error': self.token_error})
        answer: dict[str, Any] = {
            'access_token': ACCESS_TOKEN,
            'expires_in': 3599,
            'token_type': 'Bearer',
            'scope': self.granted,
        }
        if call.form.get('grant_type') == 'authorization_code' and self.refresh_token:
            answer['refresh_token'] = self.refresh_token
        return response(200, answer)


class FakeValkey:
    """``SET key value EX ttl`` and ``GETDEL key``."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.ttl: dict[str, int] = {}
        self.down = False

    def __call__(self) -> FakeValkey:
        return self

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self._up()
        self.store[key] = value
        if ex is not None:
            self.ttl[key] = ex

    async def getdel(self, key: str) -> str | None:
        self._up()
        return self.store.pop(key, None)

    async def aclose(self) -> None:
        return None

    def _up(self) -> None:
        if self.down:
            import redis

            raise redis.ConnectionError('valkey is down')


class FakeTx:
    """``project_tx`` that records whether a transaction is open."""

    def __init__(self) -> None:
        self.open = False
        self.opened = 0

    @asynccontextmanager
    async def __call__(self, session: Any, project: uuid.UUID) -> AsyncIterator[Any]:
        self.open = True
        self.opened += 1
        try:
            yield session
        finally:
            self.open = False


class FakeRepo:
    """The account repository over dicts (the SQL is the database tests' business)."""

    def __init__(self) -> None:
        self.events: dict[int, int] = {}
        self.matches: dict[int, int] = {}
        self.rows: dict[int, AccountRow] = {}
        self.secrets: dict[int, tuple[bytes | None, str | None]] = {}
        self.scopes: dict[int, list[str]] = {}
        self.sources: dict[int, dict[str, RemoteCalendar]] = {}
        self._keys = iter(range(1, 1000))

    async def list_accounts(self, session: Any, project: uuid.UUID) -> list[AccountRow]:
        return [self._shown(r) for r in self.rows.values()]

    async def get_account(
        self, session: Any, project: uuid.UUID, account_id: uuid.UUID
    ) -> AccountRow | None:
        found = [r for r in self.rows.values() if r.account_id == account_id]
        return self._shown(found[0]) if found else None

    async def upsert_google_account(
        self,
        session: Any,
        project: uuid.UUID,
        *,
        display_name: str,
        ciphertext: bytes,
        key_id: str,
        scopes: Any,
    ) -> AccountRow:
        found = [
            r
            for r in self.rows.values()
            if r.provider == 'google' and r.display_name == display_name
        ]
        if found:
            key = found[0].account_key
            await self.replace_secret(
                session, project, key, ciphertext=ciphertext, key_id=key_id, scopes=scopes
            )
            return self._shown(self.rows[key])
        key = next(self._keys)
        row = AccountRow(key, uuid.uuid4(), 'google', display_name, 'active', None, None, 0)
        self.rows[key] = row
        self.secrets[key] = (ciphertext, key_id)
        self.scopes[key] = list(scopes)
        return row

    async def replace_secret(
        self,
        session: Any,
        project: uuid.UUID,
        account_key: int,
        *,
        ciphertext: bytes,
        key_id: str,
        scopes: Any,
    ) -> None:
        self.rows[account_key] = dataclasses.replace(
            self.rows[account_key], status='active', last_error=None
        )
        self.secrets[account_key] = (ciphertext, key_id)
        self.scopes[account_key] = list(scopes)

    async def secret_of(
        self, session: Any, project: uuid.UUID, account_key: int
    ) -> tuple[bytes | None, str | None]:
        return self.secrets.get(account_key, (None, None))

    async def upsert_sources(
        self, session: Any, project: uuid.UUID, account_key: int, calendars: list[RemoteCalendar]
    ) -> None:
        known = self.sources.setdefault(account_key, {})
        for calendar in calendars:
            known[calendar.external_id] = calendar

    async def counts_of(self, session: Any, project: uuid.UUID, account_key: int) -> Counts:
        return Counts(self.events.get(account_key, 0), self.matches.get(account_key, 0))

    async def claim_disconnect(self, session: Any, project: uuid.UUID, account_key: int) -> None:
        self.rows[account_key] = dataclasses.replace(self.rows[account_key], status='disabled')

    async def account_is_active(self, session: Any, project: uuid.UUID, account_key: int) -> bool:
        row = self.rows.get(account_key)
        return (
            row is not None
            and row.status == 'active'
            and self.secrets.get(account_key, (None, None))[0] is not None
        )

    async def drop_secret(self, session: Any, project: uuid.UUID, account_key: int) -> None:
        self.rows[account_key] = dataclasses.replace(self.rows[account_key], status='disabled')
        self.secrets[account_key] = (None, None)
        self.scopes[account_key] = []

    async def delete_account(self, session: Any, project: uuid.UUID, account_key: int) -> None:
        for table in (
            self.rows,
            self.secrets,
            self.scopes,
            self.sources,
            self.events,
            self.matches,
        ):
            table.pop(account_key, None)

    def _shown(self, row: AccountRow) -> AccountRow:
        return dataclasses.replace(row, sources_enabled=0)

    def put_account(
        self, name: str = 'anna@example.org', provider: str = 'google', status: str = 'active'
    ) -> AccountRow:
        key = next(self._keys)
        row = AccountRow(key, uuid.uuid4(), provider, name, status, None, None, 0)
        self.rows[key] = row
        return row

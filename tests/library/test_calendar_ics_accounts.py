"""Adding an ICS file or a calendar link: the service steps and the one route that takes either."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT, FakeTx, secrets_folder
from _route_helpers import api_routes
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from src.core.exceptions import RequestRejectedError
from src.db.repos.library_calendar import AccountRow
from src.main import app
from src.routers.curation import library_calendar as routes
from src.schemas.curation.library_calendar import CalendarAccount
from src.services.labeling import vlm_url_policy
from src.services.library.calendar import ics_accounts, ics_fetch, secrets as calendar_secrets


SECRET_URL = 'https://cal.example.org/secret/TOKEN-CANARY-8M/anna.ics'


def _ics(*, title: str | None = 'Family', day: str = '20260301') -> bytes:
    head = f'X-WR-CALNAME:{title}\r\n' if title else ''
    return (
        'BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//t//EN\r\n'
        f'{head}BEGIN:VEVENT\r\nUID:a\r\nDTSTAMP:20260101T000000Z\r\nSUMMARY:Trip\r\n'
        f'DTSTART;VALUE=DATE:{day}\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n'
    ).encode()


class Repos:
    """The ICS account statements over lists, and the calendar repository's reads and writes."""

    def __init__(self) -> None:
        self.accounts: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []
        self.finished: list[tuple[str, Any]] = []
        self.full = False
        self.tx = FakeTx()
        self.synced: list[str] = []
        self.matched: list[tuple[int, list[str]]] = []

    async def count_accounts(self, session: Any, project: uuid.UUID) -> int:
        return 20 if self.full else len(self.accounts)

    async def create_account(self, session: Any, project: uuid.UUID, **values: Any) -> Any:
        self.accounts.append(values)
        row = AccountRow(
            len(self.accounts), uuid.uuid4(), values['provider'], values['display_name'],
            'active', None, None, 1, None,
        )  # fmt: skip
        return row, 500 + len(self.accounts)

    async def upsert_events(self, session: Any, project: uuid.UUID, key: int, rows: Any) -> int:
        self.rows.extend(rows)
        return len(rows)

    async def finish_source(self, *args: Any) -> None:
        self.finished.append(('source', args[2:]))

    async def finish_account(self, *args: Any) -> None:
        self.finished.append(('account', args[2:]))

    async def earliest_capture(self, session: Any, project: uuid.UUID) -> dt.date | None:
        return dt.date(2025, 1, 1)

    async def match_changed(
        self, session: Any, project: uuid.UUID, source_key: int, ids: list[str]
    ) -> int:
        self.matched.append((source_key, ids))
        return 0

    async def start_sync(self, session: Any, project: uuid.UUID, account_id: str) -> None:
        assert not self.tx.open
        self.synced.append(account_id)


@pytest.fixture
def repos(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Repos:
    secrets_folder(tmp_path, monkeypatch)
    made = Repos()

    async def read_values(session: Any, project: Any) -> Any:
        return SimpleNamespace(calendar_store_descriptions=False)

    monkeypatch.setattr(ics_accounts, 'ics_repo', made)
    monkeypatch.setattr(ics_accounts, 'repo', made)
    monkeypatch.setattr(ics_accounts, 'project_tx', made.tx)
    monkeypatch.setattr(ics_accounts, 'settings', SimpleNamespace(read_values=read_values))
    monkeypatch.setattr(ics_accounts, 'sources', made)
    monkeypatch.setattr(ics_accounts, 'matching', SimpleNamespace(match_changed=made.match_changed))
    vlm_url_policy.reset_policy_caches()
    monkeypatch.setattr(
        vlm_url_policy,
        '_resolve',
        lambda host: ['93.184.216.34'] if host == 'cal.example.org' else [],
    )
    return made


def _add_file(name: str | None, data: bytes) -> Any:
    return asyncio.run(ics_accounts.add_file(NO_SESSION, PROJECT, name, data))


def _add_link(url: str) -> Any:
    return asyncio.run(ics_accounts.add_link(NO_SESSION, PROJECT, url))


def test_a_file_becomes_a_snapshot_account_named_by_its_calendar(repos: Repos) -> None:
    account = _add_file('holiday.ics', _ics())
    (made,) = repos.accounts
    assert (made['provider'], made['display_name'], made['title']) == (
        'ics_file',
        'Family',
        'Family',
    )
    assert made['ciphertext'] is None
    assert [r['summary'] for r in repos.rows] == ['Trip']
    assert account.provider == 'ics_file'
    assert ('source', (501, None)) in repos.finished


def test_a_file_is_matched_to_the_events_after_it_is_stored(repos: Repos) -> None:
    _add_file('holiday.ics', _ics())
    assert repos.matched == [(501, ['a'])]


def test_a_file_without_a_calendar_title_is_named_by_its_file(repos: Repos) -> None:
    _add_file('/tmp/Lisbon trip.ics', _ics(title=None))
    assert repos.accounts[0]['display_name'] == 'Lisbon trip'
    _add_file(None, _ics(title=None))
    assert repos.accounts[1]['display_name'] == 'Calendar file'


def test_a_file_that_is_not_a_calendar_is_refused_and_nothing_is_stored(repos: Repos) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        _add_file('x.ics', b'<html></html>')
    assert (raised.value.status_code, raised.value.detail['error']) == (422, 'ics_invalid')
    assert repos.accounts == []


def test_a_file_over_the_cap_is_413(repos: Repos, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ics_fetch, 'MAX_BYTES', 50)
    with pytest.raises(RequestRejectedError) as raised:
        _add_file('x.ics', _ics())
    assert (raised.value.status_code, raised.value.detail['error']) == (413, 'ics_too_large')


def test_a_full_library_takes_no_more(repos: Repos) -> None:
    repos.full = True
    with pytest.raises(RequestRejectedError) as raised:
        _add_file('x.ics', _ics())
    assert (raised.value.status_code, raised.value.detail['error']) == (
        409,
        'calendar_account_limit',
    )
    with pytest.raises(RequestRejectedError):
        _add_link(SECRET_URL)


def test_a_link_is_sealed_named_by_its_host_and_fetched_by_a_job(repos: Repos) -> None:
    account = _add_link(SECRET_URL)
    (made,) = repos.accounts
    assert (made['provider'], made['display_name']) == ('ics_url', 'cal.example.org')
    assert calendar_secrets.unseal(made['ciphertext']) == SECRET_URL
    assert SECRET_URL.encode() not in made['ciphertext']
    assert made['key_id']
    assert repos.synced == [str(account.account_id)]
    assert 'TOKEN-CANARY-8M' not in repr(account)


def test_a_webcal_link_is_stored_as_https(repos: Repos) -> None:
    _add_link('webcal://cal.example.org/a.ics')
    assert (
        calendar_secrets.unseal(repos.accounts[0]['ciphertext']) == 'https://cal.example.org/a.ics'
    )


@pytest.mark.parametrize(
    ('url', 'code'),
    [
        ('http://cal.example.org/a.ics', 'calendar_url_denied'),
        ('https://triton-server/a.ics', 'calendar_url_denied'),
        ('https://127.0.0.1/a.ics', 'calendar_url_denied'),
        ('https://169.254.169.254/latest', 'calendar_url_denied'),
        ('https://nowhere.example.org/a.ics', 'ics_unreachable'),
    ],
)
def test_a_link_that_is_not_acceptable_is_refused_before_anything_is_stored(
    repos: Repos, url: str, code: str
) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        _add_link(url)
    assert (raised.value.status_code, raised.value.detail['error']) == (422, code)
    assert repos.accounts == []
    assert repos.synced == []
    assert 'cal.example.org' not in str(raised.value.detail)


def test_a_missing_token_key_is_503_and_stores_nothing(
    repos: Repos, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_key(secret: str) -> Any:
        raise calendar_secrets.TokenKeyError('no key')

    monkeypatch.setattr(calendar_secrets, 'seal', no_key)
    with pytest.raises(RequestRejectedError) as raised:
        _add_link(SECRET_URL)
    assert (raised.value.status_code, raised.value.detail['error']) == (
        503,
        'calendar_secrets_unavailable',
    )
    assert repos.accounts == []


# --- the route -----------------------------------------------------------------------------------


def test_the_route_is_mounted_with_both_bodies_in_the_contract() -> None:
    (route,) = [
        r.original_route
        for r in api_routes(app)
        if r.path == '/curation/projects/{project}/library/calendar/accounts/ics'
    ]
    assert set(route.methods) == {'POST'}
    assert isinstance(route, routes._NoEchoRoute)
    assert route.openapi_extra is not None
    content = route.openapi_extra['requestBody']['content']
    assert set(content) == {'multipart/form-data', 'application/json'}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, list[tuple[Any, ...]]]:
    seen: list[tuple[Any, ...]] = []
    shown = SimpleNamespace(
        account_id='a', provider='ics_url', display_name='x', status='active',
        last_sync_at=None, last_error=None, sources_enabled=1, n_events=0, n_matches=0,
    )  # fmt: skip

    async def add_link(session: Any, project: Any, url: str) -> Any:
        seen.append(('link', url))
        return shown

    async def add_file(session: Any, project: Any, name: str | None, data: bytes) -> Any:
        seen.append(('file', name, data))
        return shown

    monkeypatch.setattr(
        routes, 'ics_accounts', SimpleNamespace(add_link=add_link, add_file=add_file)
    )
    monkeypatch.setattr(routes, 'current_project_id', lambda: PROJECT)
    bare, small = FastAPI(), APIRouter()
    small.add_api_route(
        '/ics', routes.add_ics_account, methods=['POST'], route_class_override=routes._NoEchoRoute
    )
    bare.include_router(small)
    bare.dependency_overrides[routes.DbSessionDep.__metadata__[0].dependency] = lambda: None  # type: ignore[attr-defined]
    return TestClient(bare), seen


def test_a_json_body_adds_a_link(client: tuple[TestClient, list[tuple[Any, ...]]]) -> None:
    http, seen = client
    answer = http.post('/ics', json={'url': SECRET_URL})
    assert answer.status_code == 200
    assert seen == [('link', SECRET_URL)]


def test_a_multipart_file_adds_a_file(client: tuple[TestClient, list[tuple[Any, ...]]]) -> None:
    http, seen = client
    http.post('/ics', files={'file': ('trip.ics', _ics(), 'text/calendar')})
    assert seen == [('file', 'trip.ics', _ics())]


def test_neither_a_file_nor_a_link_is_422(client: tuple[TestClient, list[tuple[Any, ...]]]) -> None:
    http, seen = client
    assert http.post('/ics', files={'other': ('x', b'x')}).status_code == 422
    assert seen == []


def test_a_bad_json_body_is_422_and_never_echoes_the_link(
    client: tuple[TestClient, list[tuple[Any, ...]]],
) -> None:
    http, seen = client
    answer = http.post('/ics', json={'url': SECRET_URL, 'extra': SECRET_URL})
    assert answer.status_code == 422
    assert 'TOKEN-CANARY-8M' not in answer.text
    assert seen == []
    too_long = http.post(
        '/ics', json={'url': 'https://x.example.org/' + 'a' * 3000 + 'TOKEN-CANARY-8M'}
    )
    assert too_long.status_code == 422
    assert 'TOKEN-CANARY-8M' not in too_long.text


def test_the_account_never_carries_the_link_in_its_wire_model() -> None:
    assert not [f for f in CalendarAccount.model_fields if 'url' in f or 'secret' in f]


def test_an_account_serves_how_many_events_and_matches_a_disconnect_could_delete() -> None:
    from src.services.library.calendar.accounts import to_wire

    row = AccountRow(
        7, uuid.uuid4(), 'google', 'anna@example.org', 'active', None, None, 2, None, 412, 37
    )
    wire = to_wire(row)
    assert (wire.n_events, wire.n_matches) == (412, 37)

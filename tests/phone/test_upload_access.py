"""The production access of the upload hooks, offline: the route as tusd calls it, with no dependency override and
behind the app's own ``authenticate``, over chapter 13's key lookup, the library's owner and the person's quota
(faked at those seams).

A live device key is admitted with its own principal and its person's bytes left; a key that is unknown,
malformed, revoked, expired, a service's, limited to one library, without the ``upload`` scope or of a person
who is not active is refused as ``credential_refused``; another person's library is ``library_not_writable``;
a body over the bytes left is ``quota_exceeded``. Each answer is a 200 hook answer, the sign-in check's refusals
included: tusd turns any other status into a 500 the phone cannot tell from an outage.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from fastapi import Depends, FastAPI
from fastapi.routing import APIRoute

from phone._upload_world import (
    AUTH,
    CREDENTIAL,
    PRINCIPAL,
    PROJECT_ID,
    World,
    headers,
    install_world,
)
from src.core import auth
from src.db.repos import project_members
from src.domain.account_records import KeyRecord
from src.routers._access import required_scope, route_class
from src.routers.internal import phone as route
from src.services.accounts import AccountRefusalError, credentials, quota, rate_limits
from src.services.accounts.device_connect import DEVICE_KEY_SCOPES
from src.services.phone.upload_access import AccountUploadAccess, get_upload_access


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

NOW = dt.datetime.now(dt.UTC)
SECRET = 'ab' * 32
DEVICE_AUTH = f'Bearer op_abcd1234_{SECRET}'
OTHER_LIBRARY = uuid.UUID('33333333-3333-4333-8333-333333333333')
SIZE = 3_481_920

DEVICE_KEY = KeyRecord(
    key_key=41,
    id=CREDENTIAL,
    kind='person',
    service_name=None,
    project_id=None,
    scopes=list(DEVICE_KEY_SCOPES),
    last_used_at=None,
    expires_at=None,
    revoked_at=None,
    user_key=PRINCIPAL.person_key,
    user_id=uuid.UUID('44444444-4444-4444-8444-444444444444'),
    role='user',
    is_owner=False,
    state='active',
)


class Accounts:
    """Chapter 13 behind the adapter's seams: the key a secret finds, who owns which library, the quota."""

    def __init__(self) -> None:
        self.key: KeyRecord | None = DEVICE_KEY
        self.owners: dict[uuid.UUID, int] = {PROJECT_ID: PRINCIPAL.person_key}
        self.usage: quota.Usage | Exception = quota.Usage(used_bytes=0, quota_bytes=None)
        self.secrets_looked_up: list[str] = []
        self.owner_reads_as: list[int] = []
        self.failed_key: AccountRefusalError | None = None


@pytest.fixture
def accounts(monkeypatch: pytest.MonkeyPatch) -> Accounts:
    a = Accounts()

    async def lookup_key(secret: str) -> KeyRecord | None:
        a.secrets_looked_up.append(secret)
        return a.key

    @asynccontextmanager
    async def person_tx(user_key: int, _reason: str) -> AsyncIterator[Any]:
        a.owner_reads_as.append(user_key)
        yield SimpleNamespace(acting_as=user_key)

    async def member_role(session: Any, project_id: uuid.UUID, user_key: int) -> str | None:
        assert session.acting_as == user_key, 'the owner is read as the person, never the system'
        return 'owner' if a.owners.get(project_id) == user_key else None

    async def usage(user_key: int) -> quota.Usage:
        assert user_key == PRINCIPAL.person_key
        if isinstance(a.usage, Exception):
            raise a.usage
        return a.usage

    async def nothing(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def failed_key(*_args: Any, **_kwargs: Any) -> None:
        if a.failed_key is not None:
            raise a.failed_key

    async def owner_is_pending() -> bool:
        return False

    monkeypatch.setattr(credentials, 'lookup_key', lookup_key)
    monkeypatch.setattr(credentials, 'touch_key', nothing)
    monkeypatch.setattr(credentials, 'owner_is_pending', owner_is_pending)
    monkeypatch.setattr(rate_limits, 'count', failed_key)
    monkeypatch.setattr(auth, 'refresh_trusted_fronts', nothing)
    monkeypatch.setattr(credentials, 'person_tx', person_tx)
    monkeypatch.setattr(project_members, 'member_role', member_role)
    monkeypatch.setattr(quota, 'usage', usage)
    return a


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = install_world(monkeypatch)

    async def bind(_request: Any, slug: str) -> Any:
        project = {'photos': PROJECT_ID, 'bens': OTHER_LIBRARY}[slug]
        return SimpleNamespace(kind='library', id=project, lock_key=7)

    monkeypatch.setattr(route, 'bind_path_project', bind)
    return w


def _app() -> FastAPI:
    """The app the way ``create_app`` builds it for this route: ``authenticate`` runs first, over the route table."""
    app = FastAPI(dependencies=[Depends(auth.authenticate)])
    auth.install_account_access(app, auth.AccessRules(route_class, required_scope))
    app.include_router(route.router)
    return app


async def _create(
    authorization: str | None = DEVICE_AUTH, hook: str = 'pre-create', **header: str
) -> dict[str, Any]:
    body = {
        'Type': hook,
        'Event': {
            'Upload': {'ID': '', 'Size': SIZE, 'MetaData': {}},
            'HTTPRequest': {
                'Method': 'POST',
                'URI': '/phone/v1/uploads/',
                'Header': headers(**header),
            },
        },
    }
    sent = {} if authorization is None else {'Authorization': authorization}
    transport = httpx.ASGITransport(app=_app())
    async with httpx.AsyncClient(transport=transport, base_url='http://api-py') as client:
        response = await client.post('/internal/phone/v1/upload_hooks', json=body, headers=sent)
    assert response.status_code == 200, 'tusd treats any non-2xx answer of a hook as a 500'
    answer: dict[str, Any] = response.json()
    return answer


def _refusal(answer: dict[str, Any]) -> tuple[int, str]:
    assert answer['RejectUpload'] is True
    sent = answer['HTTPResponse']
    return sent['StatusCode'], json.loads(sent['Body'])['detail']['error']


def test_the_route_is_wired_to_the_accounts_never_to_a_refuse_everything_access() -> None:
    """The guard of the 6 Dec gate: production answered every key with ``credential_refused`` because the
    route's dependency still returned the placeholder that refuses everyone, and every test overrode it."""
    (hook_route,) = [
        r
        for r in route.router.routes
        if isinstance(r, APIRoute) and r.path.endswith('/upload_hooks')
    ]
    assert get_upload_access in [d.call for d in hook_route.dependant.dependencies]
    assert type(get_upload_access()) is AccountUploadAccess


@pytest.mark.asyncio
async def test_a_live_device_key_is_admitted_into_its_own_library(
    accounts: Accounts, world: World
) -> None:
    answer = await _create()
    assert 'RejectUpload' not in answer or answer['RejectUpload'] is False
    assert answer['ChangeFileInfo']['ID'].startswith(f'{world.device.device_key}-')
    assert accounts.secrets_looked_up == [SECRET, SECRET], 'the sign-in check, then the service'
    assert accounts.owner_reads_as == [PRINCIPAL.person_key]


@pytest.mark.asyncio
async def test_the_principal_is_the_key_and_its_person_and_the_bytes_left_are_the_persons(
    accounts: Accounts,
) -> None:
    access = get_upload_access()
    principal = await access.principal_of(DEVICE_AUTH)
    assert principal == PRINCIPAL
    assert await access.owns_library(PRINCIPAL, PROJECT_ID) is True
    assert await access.owns_library(PRINCIPAL, OTHER_LIBRARY) is False
    assert await access.bytes_left(PRINCIPAL, PROJECT_ID) is None
    accounts.usage = quota.Usage(used_bytes=4_000, quota_bytes=10_000)
    assert await access.bytes_left(PRINCIPAL, PROJECT_ID) == 6_000
    accounts.usage = quota.Usage(used_bytes=12_000, quota_bytes=10_000)
    assert await access.bytes_left(PRINCIPAL, PROJECT_ID) == 0


@pytest.mark.parametrize(
    'change',
    [
        pytest.param({'revoked_at': NOW - dt.timedelta(minutes=1)}, id='revoked'),
        pytest.param({'expires_at': NOW - dt.timedelta(seconds=1)}, id='expired'),
        pytest.param({'state': 'disabled'}, id='person-disabled'),
        pytest.param({'state': 'deleting'}, id='person-deleting'),
        pytest.param(
            {'scopes': ['library.read', 'library.write', 'curation.read']}, id='no-upload-scope'
        ),
        pytest.param({'project_id': PROJECT_ID}, id='limited-to-one-library'),
        pytest.param(
            {'kind': 'service', 'service_name': 'detector', 'user_key': None, 'state': None},
            id='service-key',
        ),
        pytest.param({'kind': 'job'}, id='job-key'),
    ],
)
@pytest.mark.asyncio
async def test_a_key_that_is_not_a_live_device_key_is_refused_as_the_credential(
    accounts: Accounts, world: World, change: dict[str, Any]
) -> None:
    accounts.key = dataclasses.replace(DEVICE_KEY, **change)
    assert _refusal(await _create()) == (401, 'credential_refused')
    assert accounts.owner_reads_as == [], 'a refused key never reaches the library'


@pytest.mark.parametrize(
    'authorization',
    [None, '', 'Bearer', 'Basic op_abcd1234_' + SECRET, 'Bearer op_ABCD1234_' + SECRET, AUTH],
)
@pytest.mark.asyncio
async def test_a_missing_or_malformed_header_is_refused_without_a_lookup(
    accounts: Accounts, world: World, authorization: str | None
) -> None:
    assert _refusal(await _create(authorization)) == (401, 'credential_refused')
    assert accounts.secrets_looked_up == []


@pytest.mark.asyncio
async def test_an_unknown_key_is_refused(accounts: Accounts, world: World) -> None:
    accounts.key = None
    assert _refusal(await _create()) == (401, 'credential_refused')


@pytest.mark.asyncio
async def test_another_persons_library_is_not_writable(accounts: Accounts, world: World) -> None:
    accounts.owners[OTHER_LIBRARY] = PRINCIPAL.person_key + 1
    assert _refusal(await _create(**{'Op-Library': 'bens'})) == (403, 'library_not_writable')


@pytest.mark.asyncio
async def test_a_device_connected_with_another_key_is_not_found(
    accounts: Accounts, world: World
) -> None:
    world.device = SimpleNamespace(device_key=12, credential_ref=uuid.uuid4())
    assert _refusal(await _create()) == (404, 'device_not_found')


@pytest.mark.asyncio
async def test_a_body_over_the_persons_bytes_left_is_refused(
    accounts: Accounts, world: World
) -> None:
    accounts.usage = quota.Usage(used_bytes=10_000, quota_bytes=10_000 + SIZE - 1)
    assert _refusal(await _create()) == (413, 'quota_exceeded')
    accounts.usage = quota.Usage(used_bytes=10_000, quota_bytes=10_000 + SIZE)
    assert 'ChangeFileInfo' in await _create(), 'exactly the bytes left still fits'


@pytest.mark.asyncio
async def test_a_person_whose_quota_cannot_be_read_stores_nothing(
    accounts: Accounts, world: World
) -> None:
    accounts.usage = AccountRefusalError(403, 'user_not_active')
    assert _refusal(await _create()) == (413, 'quota_exceeded')


@pytest.mark.asyncio
async def test_a_dead_key_at_the_finish_is_refused_without_rejecting_a_finished_upload(
    accounts: Accounts, world: World
) -> None:
    """``RejectUpload`` belongs to ``pre-create`` only (tusd hooks docs); the finish still answers 401."""
    revoked: dict[str, Any] = {'revoked_at': NOW - dt.timedelta(minutes=1)}
    accounts.key = dataclasses.replace(DEVICE_KEY, **revoked)
    answer = await _create(hook='pre-finish')
    assert 'RejectUpload' not in answer
    sent = answer['HTTPResponse']
    assert (sent['StatusCode'], json.loads(sent['Body'])['detail']['error']) == (
        401,
        'credential_refused',
    )


@pytest.mark.asyncio
async def test_a_rate_limited_dead_key_reaches_the_phone_as_the_429_with_its_wait(
    accounts: Accounts, world: World
) -> None:
    accounts.key = None
    accounts.failed_key = AccountRefusalError(429, 'too_many_attempts', retry_after=42)
    answer = await _create()
    assert answer['RejectUpload'] is True
    sent = answer['HTTPResponse']
    assert sent['StatusCode'] == 429
    assert sent['Header']['Retry-After'] == '42'
    assert json.loads(sent['Body'])['detail']['error'] == 'too_many_attempts'

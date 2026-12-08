"""The device connect without a database: the PKCE check, the code and its digest, the redirect, the access
rows and the answers of the two routes (chapter 16, lane L-DC; RFC 7636 section 4.6, RFC 8252 section 7.1)."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import uuid
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI

from src.core.auth import Principal, require_reauth
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.domain import access, phone_words
from src.domain.api_key_records import KeyRow
from src.routers._access import ROUTE_ACCESS
from src.routers.curation import account_devices, auth_device
from src.routers.curation.projects import global_router
from src.schemas.curation.accounts import ApiKeyCreated
from src.services.accounts import audit, device_connect, rate_limits
from src.services.accounts.api_keys import CreatedKey


# RFC 7636 appendix B
VERIFIER = 'dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk'
CHALLENGE = 'E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM'


def test_the_rfc_7636_vector_matches_and_a_neighbour_does_not() -> None:
    assert device_connect.challenge_matches(VERIFIER, CHALLENGE)
    assert not device_connect.challenge_matches(VERIFIER[:-1] + 'j', CHALLENGE)
    assert not device_connect.challenge_matches(VERIFIER, CHALLENGE[:-1] + 'N')
    assert not device_connect.challenge_matches('', CHALLENGE)


def test_a_code_is_43_url_safe_characters_and_the_database_keeps_only_its_sha256() -> None:
    code = device_connect.new_code()
    assert re.fullmatch(r'[A-Za-z0-9_-]{43}', code)
    assert device_connect.new_code() != code
    assert device_connect.code_digest(code) == hashlib.sha256(code.encode()).digest()
    assert len(device_connect.code_digest(code)) == 32


def test_the_redirect_is_the_private_use_scheme_with_the_code_and_the_state_quoted() -> None:
    url = device_connect.redirect_url('abc_DEF-123', 'a b&c=d/é')
    parts = urlsplit(url)
    assert parts.scheme == 'io.github.davidamacey.cropwright'
    assert parts.netloc == 'connect'
    assert parse_qs(parts.query) == {'code': ['abc_DEF-123'], 'state': ['a b&c=d/é']}
    assert url.startswith('io.github.davidamacey.cropwright://connect?code=abc_DEF-123&state=')
    assert ' ' not in url


def test_the_key_a_phone_gets_holds_exactly_the_four_scopes_and_names_the_device() -> None:
    assert device_connect.DEVICE_KEY_SCOPES == (
        'library.read',
        'library.write',
        'upload',
        'curation.read',
    )
    assert set(device_connect.DEVICE_KEY_SCOPES) <= set(access.PERSON_KEY_SCOPES)
    assert device_connect.key_name("Anna's iPhone") == "Cropwright on Anna's iPhone"


def test_a_code_lives_five_minutes() -> None:
    assert device_connect.CODE_TTL.total_seconds() == 300


def test_the_token_route_is_public_and_the_connect_route_is_session() -> None:
    assert ('POST', '/curation/auth/device/token') in access.PUBLIC_ROUTES
    assert ROUTE_ACCESS[('POST', '/curation/account/devices/connect')] == 'session'


def test_the_token_limits_are_per_address_and_per_code() -> None:
    assert access.RATE_LIMITS['device_token_address'] == '30/minute'
    assert access.RATE_LIMITS['device_code_wrong'] == '10/15 minutes'


def test_one_sentence_serves_every_refusal_of_the_token_route() -> None:
    assert phone_words.REFUSAL_WORDS['device_code_invalid'].startswith('That sign-in code')


# --- the routes -------------------------------------------------------------------------------


@pytest.fixture
def app() -> FastAPI:
    """The two routes on a bare app: the service, the step-up and the transport check are replaced."""
    app = FastAPI()
    app.add_exception_handler(RequestRejectedError, request_rejected_response)  # type: ignore[arg-type]
    app.include_router(global_router, prefix='/curation')
    app.dependency_overrides[require_reauth] = lambda: Principal(
        kind='user', scopes=frozenset(), user_key=7, session_key=1
    )
    app.dependency_overrides[account_devices.require_secure_transport] = lambda: None
    app.dependency_overrides[auth_device.require_secure_transport] = lambda: None
    return app


async def _post(app: FastAPI, path: str, body: dict[str, Any]) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://api') as client:
        return await client.post(path, json=body)


def _key_row() -> KeyRow:
    return KeyRow(
        key_key=1,
        id=uuid.uuid4(),
        name="Cropwright on Anna's iPhone",
        prefix='abcd1234',
        scopes=list(device_connect.DEVICE_KEY_SCOPES),
        project_id=None,
        project_name=None,
        created_at=dt.datetime.now(dt.UTC),
        last_used_at=None,
        expires_at=None,
        revoked_at=None,
    )


CONNECT = {
    'device_name': "Anna's iPhone",
    'platform': 'ios',
    'challenge': CHALLENGE,
    'state': 'k3j9x',
    'project': 'holiday',
}


@pytest.mark.asyncio
async def test_connect_answers_the_redirect_the_service_built(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def issue(user_key: int, **kw: Any) -> str:
        seen.update(user_key=user_key, **kw)
        return 'io.github.davidamacey.cropwright://connect?code=C&state=k3j9x'

    monkeypatch.setattr(device_connect, 'issue_code', issue)
    answer = await _post(app, '/curation/account/devices/connect', CONNECT)
    assert answer.status_code == 200
    assert answer.json() == {
        'redirect': 'io.github.davidamacey.cropwright://connect?code=C&state=k3j9x'
    }
    assert seen['user_key'] == 7
    assert (seen['project_slug'], seen['platform'], seen['challenge']) == (
        'holiday',
        'ios',
        CHALLENGE,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change',
    [
        {'challenge': 'short'},
        {'challenge': CHALLENGE + 'A'},
        {'device_name': ''},
        {'device_name': 'x' * 81},
        {'platform': 'windows'},
        {'state': ''},
    ],
)
async def test_connect_refuses_a_body_that_breaks_the_wire_rules(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
) -> None:
    async def never(*_a: Any, **_k: Any) -> str:
        raise AssertionError('the service must not be reached')

    monkeypatch.setattr(device_connect, 'issue_code', never)
    answer = await _post(app, '/curation/account/devices/connect', {**CONNECT, **change})
    assert answer.status_code == 422


@pytest.mark.asyncio
async def test_connect_for_a_library_the_person_does_not_own_is_404_project_not_found(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_a: Any, **_k: Any) -> str:
        raise device_connect.LibraryNotOwnedError

    monkeypatch.setattr(device_connect, 'issue_code', refuse)
    answer = await _post(app, '/curation/account/devices/connect', CONNECT)
    assert (answer.status_code, answer.json()['detail']['error']) == (404, 'project_not_found')


@pytest.mark.asyncio
async def test_the_token_answer_is_the_key_once_and_never_cached(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def redeem(code: str, verifier: str, context: Any) -> CreatedKey:
        assert (code, verifier) == ('c' * 43, VERIFIER)
        return CreatedKey(_key_row(), 'op_abcd1234_' + '0' * 64)

    monkeypatch.setattr(device_connect, 'redeem_code', redeem)
    answer = await _post(
        app, '/curation/auth/device/token', {'code': 'c' * 43, 'code_verifier': VERIFIER}
    )
    assert answer.status_code == 200
    assert answer.headers['cache-control'] == 'no-store'
    assert answer.headers['pragma'] == 'no-cache'
    body = ApiKeyCreated.model_validate(answer.json())
    assert body.secret == 'op_abcd1234_' + '0' * 64


@pytest.mark.asyncio
async def test_every_refusal_of_the_token_route_is_the_same_401(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_a: Any, **_k: Any) -> CreatedKey:
        raise device_connect.invalid_code()

    monkeypatch.setattr(device_connect, 'redeem_code', refuse)
    answer = await _post(
        app, '/curation/auth/device/token', {'code': 'c' * 43, 'code_verifier': VERIFIER}
    )
    assert answer.status_code == 401
    assert answer.json() == {
        'detail': {
            'error': 'device_code_invalid',
            'message': phone_words.REFUSAL_WORDS['device_code_invalid'],
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'body',
    [
        {'code': 'short', 'code_verifier': VERIFIER},
        {'code': 'c' * 43, 'code_verifier': 'v' * 42},
        {'code': 'c' * 43, 'code_verifier': 'v' * 129},
        {'code': 'c' * 43},
    ],
)
async def test_a_token_body_that_breaks_the_wire_rules_is_422(
    app: FastAPI, body: dict[str, Any]
) -> None:
    answer = await _post(app, '/curation/auth/device/token', body)
    assert answer.status_code == 422


def test_the_address_of_a_caller_without_one_is_the_shared_unknown_key() -> None:
    assert rate_limits.address_key(None) == 'unknown'


# --- the limits and the order of the checks, on the real limiter over in-memory storage ----------------


@pytest.fixture
def limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    """``limits`` 5.8.0 moving window over its in-memory async storage: the limiter's own counting, with
    no Valkey (https://limits.readthedocs.io/en/stable/async.html)."""
    from limits.aio.storage import MemoryStorage
    from limits.aio.strategies import MovingWindowRateLimiter

    async def no_audit(*_a: Any, **_k: Any) -> None:
        return None

    shared = MemoryStorage()
    monkeypatch.setattr(rate_limits, '_limiter', lambda: MovingWindowRateLimiter(shared))
    monkeypatch.setattr(audit, 'record', no_audit)


class _FakeTx:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_a: object) -> None:
        return None


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """One live code in place of the table, a transaction that holds nothing, and a spent-code record."""
    from src.db.repos import phone_connect

    state: dict[str, Any] = {'used': 0, 'live': True}
    monkeypatch.setattr(device_connect, '_redeem_tx', lambda: _FakeTx())

    async def lock(_s: Any, digest: bytes, _now: Any) -> Any:
        if not state['live']:
            return None
        return phone_connect.LiveCode(7, "Anna's iPhone", CHALLENGE)

    async def use(*_a: Any) -> None:
        state['used'] += 1
        state['live'] = False

    monkeypatch.setattr(phone_connect, 'lock_live_code', lock)
    monkeypatch.setattr(phone_connect, 'use_code', use)
    return state


CONTEXT = audit.AuditContext(ip='203.0.113.9')


@pytest.mark.asyncio
async def test_eleven_wrong_verifiers_for_one_code_lock_it_even_for_the_right_verifier(
    limiter: None, stored: dict[str, Any]
) -> None:
    from src.services.accounts import AccountRefusalError

    for _ in range(10):
        with pytest.raises(RequestRejectedError) as caught:
            await device_connect._spend('c' * 43, 'w' * 43, CONTEXT)
        assert caught.value.status_code == 401
    with pytest.raises(AccountRefusalError) as locked:
        await device_connect._spend('c' * 43, VERIFIER, CONTEXT)
    assert (locked.value.status, locked.value.code) == (429, 'too_many_attempts')
    assert stored['used'] == 0


@pytest.mark.asyncio
async def test_the_right_verifier_spends_the_code_once_and_a_second_call_finds_none(
    limiter: None, stored: dict[str, Any]
) -> None:
    spent = await device_connect._spend('c' * 43, VERIFIER, CONTEXT)
    assert (spent.user_key, spent.device_name) == (7, "Anna's iPhone")
    assert stored['used'] == 1
    with pytest.raises(RequestRejectedError):
        await device_connect._spend('c' * 43, VERIFIER, CONTEXT)
    assert stored['used'] == 1


@pytest.mark.asyncio
async def test_thirty_calls_a_minute_from_one_address_then_429(
    limiter: None, stored: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.accounts import AccountRefusalError

    stored['live'] = False
    for _ in range(30):
        with pytest.raises(RequestRejectedError):
            await device_connect.redeem_code('c' * 43, VERIFIER, CONTEXT)
    with pytest.raises(AccountRefusalError) as limited:
        await device_connect.redeem_code('c' * 43, VERIFIER, CONTEXT)
    assert (limited.value.status, limited.value.code) == (429, 'too_many_attempts')
    other = audit.AuditContext(ip='203.0.113.10')
    with pytest.raises(RequestRejectedError):
        await device_connect.redeem_code('c' * 43, VERIFIER, other)


@pytest.mark.asyncio
async def test_the_key_is_made_with_a_device_connected_row_written_in_the_keys_transaction(
    limiter: None, stored: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``device_connected`` row rides the key's transaction (``within``): it carries the device name and
    the key's id, never the code, the verifier or the secret."""
    from src.services.accounts import api_keys

    seen: dict[str, Any] = {}
    key_id = uuid.uuid4()

    async def create(*_a: Any, within: Any = None, **_k: Any) -> CreatedKey:
        seen['within'] = within
        return CreatedKey(_key_row(), 'op_abcd1234_' + '0' * 64)

    async def record_in(
        session: Any, kind: str, outcome: str, context: Any, **fields: Any
    ) -> uuid.UUID:
        seen['row'] = (session, kind, outcome, fields)
        return uuid.uuid4()

    monkeypatch.setattr(api_keys, 'create_key', create)
    monkeypatch.setattr(audit, 'record_in', record_in)
    await device_connect.redeem_code('c' * 43, VERIFIER, CONTEXT)
    assert seen['within'] is not None, 'the audit row must be written inside the key transaction'
    marker = object()
    await seen['within'](marker, key_id)
    session, kind, outcome, fields = seen['row']
    assert (session, kind, outcome) == (marker, 'device_connected', 'ok')
    assert fields['subject_user_key'] == 7
    assert fields['detail'] == {'device': "Anna's iPhone", 'key_id': str(key_id)}
    assert audit.clean_detail(fields['detail'])
    for hidden in ('c' * 43, VERIFIER, '0' * 64):
        assert hidden not in str(fields)

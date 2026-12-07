"""Passkeys through the real app (chapter 13 lane L-PK; INTERFACE sections 6 and 8).

The responses are made by a software authenticator written here from the WebAuthn specification with
``cryptography`` and ``cbor2`` (the libraries py_webauthn itself uses); nothing is captured from a person's
device. The server side is py_webauthn 3.0.1 unmodified: these tests prove how this app calls it (the
relying party, the origin, the challenge, the counter, the person), not the library. The statements are
proven on PostgreSQL in ``tests/db/test_accounts_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import struct
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import cbor2
import pytest
from _client import cookie_header, set_cookies
from _world import NOW, PASSWORD, World
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from sqlalchemy.exc import IntegrityError
from webauthn import base64url_to_bytes
from webauthn.helpers import bytes_to_base64url

from src.config.accounts import account_settings
from src.db.repos import accounts
from src.domain.access import FLOW_TTL, SESSION_COOKIE
from src.domain.account_records import FlowRecord, PasskeyRecord, SignInWays
from src.domain.account_words import PASSKEY_WORDS
from src.services.accounts import audit, passkeys, sessions, setup_links


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.real_auth
LOCAL = 'http://localhost:5184'
LAN = 'https://photos.example.test:5184'
ACCOUNT = '/curation/account/passkeys'
SETUP = '/curation/auth/setup'


class SoftAuthenticator:
    """A platform authenticator in software: one ES256 key and a counter."""

    def __init__(self, *, rp_id: str = 'localhost', origin: str = LOCAL, counter: int = 1) -> None:
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.credential_id = os.urandom(32)
        self.rp_id = rp_id
        self.origin = origin
        self.counter = counter

    def _cose_key(self) -> bytes:
        point = self.key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
        return cbor2.dumps({1: 2, 3: -7, -1: 1, -2: point[1:33], -3: point[33:]})

    def _auth_data(self, rp_id: str, flags: int, attested: bytes = b'') -> bytes:
        return (
            hashlib.sha256(rp_id.encode()).digest()
            + bytes([flags])
            + struct.pack('>I', self.counter)
            + attested
        )

    def create(
        self,
        options: dict[str, Any],
        *,
        origin: str | None = None,
        rp_id: str | None = None,
        verified: bool = True,
    ) -> dict[str, Any]:
        """The answer of ``navigator.credentials.create()`` to the options the server sent."""
        client = json.dumps(
            {
                'type': 'webauthn.create',
                'challenge': options['challenge'],
                'origin': origin or self.origin,
            }
        ).encode()
        attested = (
            bytes(16)
            + struct.pack('>H', len(self.credential_id))
            + self.credential_id
            + self._cose_key()
        )
        flags = 0x01 | (0x04 if verified else 0) | 0x40
        att = cbor2.dumps(
            {
                'fmt': 'none',
                'attStmt': {},
                'authData': self._auth_data(rp_id or self.rp_id, flags, attested),
            }
        )
        return {
            'id': bytes_to_base64url(self.credential_id),
            'rawId': bytes_to_base64url(self.credential_id),
            'type': 'public-key',
            'response': {
                'clientDataJSON': bytes_to_base64url(client),
                'attestationObject': bytes_to_base64url(att),
                'transports': ['internal', 'hybrid'],
            },
            'clientExtensionResults': {},
        }

    def get(
        self,
        options: dict[str, Any],
        *,
        user_handle: bytes | None,
        origin: str | None = None,
        rp_id: str | None = None,
        verified: bool = True,
        counter: int | None = None,
    ) -> dict[str, Any]:
        """The answer of ``navigator.credentials.get()`` to the options the server sent."""
        if counter is not None:
            self.counter = counter
        client = json.dumps(
            {
                'type': 'webauthn.get',
                'challenge': options['challenge'],
                'origin': origin or self.origin,
            }
        ).encode()
        auth = self._auth_data(rp_id or self.rp_id, 0x01 | (0x04 if verified else 0))
        signature = self.key.sign(auth + hashlib.sha256(client).digest(), ec.ECDSA(hashes.SHA256()))
        return {
            'id': bytes_to_base64url(self.credential_id),
            'rawId': bytes_to_base64url(self.credential_id),
            'type': 'public-key',
            'response': {
                'clientDataJSON': bytes_to_base64url(client),
                'authenticatorData': bytes_to_base64url(auth),
                'signature': bytes_to_base64url(signature),
                'userHandle': None if user_handle is None else bytes_to_base64url(user_handle),
            },
            'clientExtensionResults': {},
        }


@dataclass
class Store:
    """The passkey and flow rows the fake statements keep (the real ones are planned on PostgreSQL)."""

    world: World
    passkeys: dict[int, PasskeyRecord] = field(default_factory=dict)
    flows: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)

    def of(self, user_key: int) -> list[PasskeyRecord]:
        found = [p for p in self.passkeys.values() if p.user_key == user_key]
        return sorted(found, key=lambda p: (p.created_at, p.passkey_key))


@pytest.fixture
def store(world: World, monkeypatch: pytest.MonkeyPatch) -> Store:
    """The account statements for passkeys and ceremonies, on dictionaries."""
    state = Store(world)

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[object]:
        yield object()

    monkeypatch.setattr(passkeys, 'credential_tx', tx)

    def patch(name: str) -> Any:
        def wrap(function: Any) -> Any:
            monkeypatch.setattr(accounts, name, function)
            return function

        return wrap

    @patch('count_passkeys')
    async def count_passkeys(_s: Any, user_key: int) -> int:
        return len(state.of(user_key))

    @patch('passkey_descriptors')
    async def passkey_descriptors(_s: Any, user_key: int, *, limit: int) -> list[Any]:
        return [(p.credential_id, p.transports) for p in state.of(user_key)][:limit]

    @patch('passkey_by_credential_id')
    async def by_credential(_s: Any, credential_id: bytes) -> Any:
        return next((p for p in state.passkeys.values() if p.credential_id == credential_id), None)

    @patch('use_passkey')
    async def use_passkey(
        _s: Any, key: int, *, expected_count: int, new_count: int, backed_up: bool, now: dt.datetime
    ) -> bool:
        row = state.passkeys[key]
        if row.sign_count != expected_count:
            return False
        state.passkeys[key] = replace(
            row, sign_count=new_count, backed_up=backed_up, last_used_at=now
        )
        return True

    @patch('passkey_page')
    async def passkey_page(_s: Any, user_key: int, *, limit: int, after: Any) -> list[Any]:
        rows = state.of(user_key)
        if after is not None:
            rows = [p for p in rows if (p.created_at, p.passkey_key) > after]
        return rows[:limit]

    @patch('passkey_of_user')
    async def of_user(_s: Any, user_key: int, passkey_id: uuid.UUID) -> Any:
        return next((p for p in state.of(user_key) if p.id == passkey_id), None)

    @patch('rename_passkey')
    async def rename_passkey(_s: Any, user_key: int, passkey_id: uuid.UUID, name: str) -> Any:
        row = next((p for p in state.of(user_key) if p.id == passkey_id), None)
        if row is not None:
            state.passkeys[row.passkey_key] = row = replace(row, name=name)
        return row

    @patch('delete_passkey')
    async def delete_passkey(_s: Any, user_key: int, passkey_id: uuid.UUID) -> Any:
        row = next((p for p in state.of(user_key) if p.id == passkey_id), None)
        if row is not None:
            del state.passkeys[row.passkey_key]
        return row

    @patch('sign_in_ways')
    async def sign_in_ways(_s: Any, user_key: int, *, excluding: uuid.UUID) -> Any:
        user = world.users[user_key]
        others = sum(1 for p in state.of(user_key) if p.id != excluding)
        return SignInWays(user.password_hash is not None, False, others)

    @patch('insert_passkey')
    async def insert_passkey(_s: Any, **kw: Any) -> Any:
        if any(p.credential_id == kw['credential_id'] for p in state.passkeys.values()):
            raise IntegrityError('INSERT', {}, Exception('uq_passkeys_credential_id'))
        key = len(state.passkeys) + 1
        created = kw.pop('now')
        row = PasskeyRecord(
            passkey_key=key, id=uuid.uuid4(), created_at=created, last_used_at=None, **kw
        )
        state.passkeys[key] = row
        return row

    @patch('insert_flow')
    async def insert_flow(_s: Any, **kw: Any) -> uuid.UUID:
        flow_id = uuid.uuid4()
        state.flows[flow_id] = {**kw, 'used_at': None}
        return flow_id

    @patch('consume_flow')
    async def consume_flow(_s: Any, flow_id: uuid.UUID, kind: str, now: dt.datetime) -> Any:
        flow = state.flows.get(flow_id)
        if flow is None or flow['kind'] != kind or flow['used_at'] or flow['expires_at'] <= now:
            return None
        flow['used_at'] = now
        return FlowRecord(flow['challenge'], flow['user_key'], flow['session_key'])

    return state


def _post(
    client: TestClient, path: str, token: str | None = None, *, origin: str = LOCAL, **body: Any
) -> Any:
    headers = {'origin': origin, **({} if token is None else cookie_header(token))}
    return client.post(path, json=body or None, headers=headers)


def _sign_in(client: TestClient, world: World, **changes: Any) -> tuple[Any, str]:
    person = world.add_user(**changes)
    answer = client.post(
        '/curation/auth/login',
        json={'email': person.email, 'password': PASSWORD},
        headers={'origin': LOCAL},
    )
    assert answer.status_code == 200, answer.text
    cookie = set_cookies(answer)[0]
    return person, cookie.split(';', 1)[0].split('=', 1)[1]


def _register(client: TestClient, token: str, auth: SoftAuthenticator, **overrides: Any) -> Any:
    options = _post(client, f'{ACCOUNT}/options', token)
    assert options.status_code == 200, options.text
    served = options.json()
    credential = auth.create(served['options'], **overrides)
    return _post(client, ACCOUNT, token, flow_id=served['flow_id'], credential=credential), served


# --- registration from a signed-in session ---------------------------------------------------


def test_the_options_name_the_person_by_their_public_id_and_ask_for_a_resident_verified_key(
    client: TestClient, world: World, store: Store
) -> None:
    person, token = _sign_in(client, world)
    answer = _post(client, f'{ACCOUNT}/options', token)
    options = answer.json()['options']
    assert options['rp']['id'] == 'localhost'
    assert base64url_to_bytes(options['user']['id']) == person.id.bytes
    assert person.email not in options['user']['id']
    selection = options['authenticatorSelection']
    assert selection['residentKey'] == 'required'
    assert selection['userVerification'] == 'required'
    assert options['attestation'] == 'none'
    assert options['timeout'] == int(FLOW_TTL.total_seconds() * 1000)
    flow = next(iter(store.flows.values()))
    assert flow['kind'] == 'passkey_register'
    assert flow['expires_at'] - flow['now'] == FLOW_TTL
    assert flow['user_key'] == person.user_key


def test_the_options_exclude_the_credentials_the_person_already_has(
    client: TestClient, world: World, store: Store
) -> None:
    _, token = _sign_in(client, world)
    first = SoftAuthenticator()
    assert _register(client, token, first)[0].status_code == 200
    excluded = _post(client, f'{ACCOUNT}/options', token).json()['options']['excludeCredentials']
    assert [base64url_to_bytes(e['id']) for e in excluded] == [first.credential_id]
    assert excluded[0]['transports'] == ['internal', 'hybrid']


def test_a_valid_registration_stores_the_passkey_and_audits_it(
    client: TestClient, world: World, store: Store
) -> None:
    person, token = _sign_in(client, world)
    auth = SoftAuthenticator()
    answer, _ = _register(client, token, auth)
    assert answer.status_code == 200, answer.text
    view = answer.json()
    assert view['name'].startswith('Passkey added ')
    assert view['transports'] == ['internal', 'hybrid']
    assert view['last_used_at'] is None
    [row] = store.of(person.user_key)
    assert row.credential_id == auth.credential_id
    assert row.sign_count == 1
    assert 'passkey_added' in world.kinds()
    added = next(e for e in world.audit if e['kind'] == 'passkey_added')
    assert added['detail']['passkey_id'] == str(row.id)
    assert str(auth.credential_id) not in json.dumps(world.audit, default=str)


def test_a_registration_without_a_fresh_step_up_is_refused_before_a_flow_is_made(
    client: TestClient, world: World, store: Store
) -> None:
    person, token = _sign_in(client, world)
    record = next(iter(world.sessions.values()))
    record['reauth_at'] = NOW - dt.timedelta(minutes=30)
    answer = _post(client, f'{ACCOUNT}/options', token)
    assert answer.status_code == 403
    assert answer.json()['detail']['error'] == 'reauth_required'
    assert store.flows == {}
    assert person


@pytest.mark.parametrize(
    ('mutation', 'code'),
    [
        ('replay', 400),
        ('wrong_origin', 400),
        ('wrong_rp', 400),
        ('no_user_verification', 400),
        ('other_challenge', 400),
    ],
)
def test_a_registration_that_does_not_match_its_ceremony_is_refused(
    client: TestClient, world: World, store: Store, mutation: str, code: int
) -> None:
    person, token = _sign_in(client, world)
    auth = SoftAuthenticator()
    served = _post(client, f'{ACCOUNT}/options', token).json()
    by_mutation: dict[str, dict[str, Any]] = {
        'wrong_origin': {'origin': 'http://localhost:9999'},
        'wrong_rp': {'rp_id': 'evil.test'},
        'no_user_verification': {'verified': False},
    }
    overrides = by_mutation.get(mutation, {})
    credential = auth.create(served['options'], **overrides)
    if mutation == 'other_challenge':
        other = _post(client, f'{ACCOUNT}/options', token).json()
        credential = auth.create(other['options'])
    if mutation == 'replay':
        good = _post(client, ACCOUNT, token, flow_id=served['flow_id'], credential=credential)
        assert good.status_code == 200
        store.passkeys.clear()
    answer = _post(client, ACCOUNT, token, flow_id=served['flow_id'], credential=credential)
    assert answer.status_code == code, answer.text
    assert answer.json()['detail']['error'] == 'passkey_failed'
    assert store.of(person.user_key) == []


def test_an_expired_ceremony_is_refused(
    client: TestClient, world: World, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, token = _sign_in(client, world)
    auth = SoftAuthenticator()
    served = _post(client, f'{ACCOUNT}/options', token).json()
    later = sessions.utc_now() + FLOW_TTL + dt.timedelta(seconds=1)
    monkeypatch.setattr(sessions, 'utc_now', lambda: later)
    credential = auth.create(served['options'])
    answer = _post(client, ACCOUNT, token, flow_id=served['flow_id'], credential=credential)
    assert answer.status_code == 400
    assert answer.json()['detail']['error'] == 'passkey_failed'


def test_a_ceremony_made_for_one_person_cannot_be_finished_by_another(
    client: TestClient, world: World, store: Store
) -> None:
    _, mine = _sign_in(client, world)
    other, theirs = _sign_in(client, world)
    auth = SoftAuthenticator()
    served = _post(client, f'{ACCOUNT}/options', mine).json()
    credential = auth.create(served['options'])
    answer = _post(client, ACCOUNT, theirs, flow_id=served['flow_id'], credential=credential)
    assert answer.status_code == 400
    assert store.of(other.user_key) == []


def test_the_same_credential_cannot_be_added_twice(
    client: TestClient, world: World, store: Store
) -> None:
    _, token = _sign_in(client, world)
    auth = SoftAuthenticator()
    assert _register(client, token, auth)[0].status_code == 200
    again, _ = _register(client, token, auth)
    assert again.status_code == 400
    assert again.json()['detail']['error'] == 'passkey_failed'


def test_the_relying_party_is_the_host_of_the_allowed_origin_never_the_host_header(
    client: TestClient, world: World, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', LAN)
    account_settings.cache_clear()
    _, token = _sign_in(client, world)
    options = client.post(
        f'{ACCOUNT}/options',
        headers={'origin': LAN, 'host': 'evil.test', **cookie_header(token)},
    ).json()['options']
    assert options['rp']['id'] == 'photos.example.test'
    auth = SoftAuthenticator(rp_id='photos.example.test', origin=LAN)
    served = client.post(
        f'{ACCOUNT}/options', headers={'origin': LAN, **cookie_header(token)}
    ).json()
    done = client.post(
        ACCOUNT,
        json={'flow_id': served['flow_id'], 'credential': auth.create(served['options'])},
        headers={'origin': LAN, **cookie_header(token)},
    )
    assert done.status_code == 200, done.text


@pytest.mark.parametrize('origin', ['http://127.0.0.1:5184', 'http://[::1]:5184'])
def test_an_ip_address_cannot_be_a_relying_party(
    client: TestClient, world: World, store: Store, origin: str
) -> None:
    _, token = _sign_in(client, world)
    answer = _post(client, f'{ACCOUNT}/options', token, origin=origin)
    assert answer.status_code == 403
    assert answer.json()['detail']['error'] == 'passkey_unavailable'
    assert store.flows == {}


def test_a_request_with_no_origin_header_gets_no_ceremony(
    client: TestClient, world: World, store: Store
) -> None:
    _, token = _sign_in(client, world)
    answer = client.post(
        f'{ACCOUNT}/options', headers={'sec-fetch-site': 'same-origin', **cookie_header(token)}
    )
    assert answer.status_code == 403
    assert answer.json()['detail']['error'] == 'passkey_unavailable'


def test_a_key_cannot_register_a_passkey(client: TestClient, world: World, store: Store) -> None:
    answer = client.post(
        f'{ACCOUNT}/options',
        headers={'origin': LOCAL, 'authorization': 'Bearer op_abcd1234_' + 'a' * 64},
    )
    assert answer.status_code == 401
    assert SESSION_COOKIE


def test_a_session_ceremony_options_are_counted_per_address(
    client: TestClient, world: World, store: Store
) -> None:
    _, token = _sign_in(client, world)
    codes = [_post(client, f'{ACCOUNT}/options', token).status_code for _ in range(62)]
    assert codes[:60] == [200] * 60
    assert codes[60] == 429
    assert len(store.flows) == 60


# --- registration from a setup link -----------------------------------------------------------


async def _link(world: World, user_key: int) -> str:
    issued = await setup_links.issue(
        cast('AsyncSession', None),  # the fake repositories ignore the session
        user_key=user_key,
        context=audit.AuditContext(),
        now=NOW,
    )
    return issued.token


@pytest.mark.asyncio
async def test_a_setup_link_makes_a_passkey_only_account_with_the_typed_email_and_signs_it_in(
    client: TestClient, world: World, store: Store
) -> None:
    person = world.add_user(state='pending', password_hash=None, email=None)
    token = await _link(world, person.user_key)
    served = _post(client, f'{SETUP}/{token}/passkey/options').json()
    options = served['options']
    assert base64url_to_bytes(options['user']['id']) == person.id.bytes
    auth = SoftAuthenticator()
    credential = auth.create(options)
    refused = _post(
        client, f'{SETUP}/{token}/passkey/verify', flow_id=served['flow_id'], credential=credential
    )
    assert (refused.status_code, refused.json()['detail']['error']) == (422, 'email_required')
    assert store.passkeys == {}
    done = _post(
        client,
        f'{SETUP}/{token}/passkey/verify',
        flow_id=served['flow_id'],
        credential=credential,
        display_name='Ben',
        email='ben@example.test',
    )
    assert done.status_code == 200, done.text
    stored = world.users[person.user_key]
    assert (stored.email, stored.display_name) == ('ben@example.test', 'Ben')
    body = done.json()
    assert body['auth_method'] == 'setup'
    assert body['user']['passkey_count'] == 1
    assert body['user']['has_password'] is False
    assert world.users[person.user_key].state == 'active'
    assert SESSION_COOKIE in set_cookies(done)[0]
    assert {'setup_completed', 'passkey_added'} <= set(world.kinds())
    # the link is spent
    again = _post(client, f'{SETUP}/{token}/passkey/options')
    assert again.status_code == 404


@pytest.mark.asyncio
async def test_a_setup_ceremony_cannot_be_finished_with_another_persons_link(
    client: TestClient, world: World, store: Store
) -> None:
    mine = world.add_user(state='pending', password_hash=None)
    theirs = world.add_user(state='pending', password_hash=None)
    my_link = await _link(world, mine.user_key)
    their_link = await _link(world, theirs.user_key)
    served = _post(client, f'{SETUP}/{my_link}/passkey/options').json()
    auth = SoftAuthenticator()
    done = _post(
        client,
        f'{SETUP}/{their_link}/passkey/verify',
        flow_id=served['flow_id'],
        credential=auth.create(served['options']),
    )
    assert done.status_code == 400
    assert store.passkeys == {}


# --- sign in with a discoverable credential -------------------------------------------------


def _enrol(
    client: TestClient, world: World, *, passwordless: bool = False
) -> tuple[Any, SoftAuthenticator]:
    """A person with one passkey (and, unless ``passwordless``, a password), no session kept."""
    person, token = _sign_in(client, world)
    auth = SoftAuthenticator()
    assert _register(client, token, auth)[0].status_code == 200
    if passwordless:
        world.users[person.user_key] = replace(world.users[person.user_key], password_hash=None)
    return person, auth


def _passkey_sign_in(
    client: TestClient,
    auth: SoftAuthenticator,
    handle: bytes | None,
    *,
    request_origin: str = LOCAL,
    **overrides: Any,
) -> Any:
    options = _post(client, '/curation/auth/passkey/sign_in/options', origin=request_origin)
    assert options.status_code == 200, options.text
    served = options.json()
    assertion = auth.get(served['options'], user_handle=handle, **overrides)
    return _post(
        client,
        '/curation/auth/passkey/sign_in/verify',
        origin=request_origin,
        flow_id=served['flow_id'],
        credential=assertion,
    )


def _reasons(world: World) -> list[str]:
    return [e['detail']['reason'] for e in world.audit if e['kind'] == 'sign_in_failed']


def test_the_sign_in_options_name_no_credential_and_ask_for_user_verification(
    client: TestClient, world: World, store: Store
) -> None:
    options = _post(client, '/curation/auth/passkey/sign_in/options').json()['options']
    assert not options.get('allowCredentials')
    assert options['userVerification'] == 'required'
    assert options['rpId'] == 'localhost'
    flow = next(iter(store.flows.values()))
    assert (flow['kind'], flow['user_key']) == ('passkey_sign_in', None)
    assert flow['expires_at'] - flow['now'] == FLOW_TTL


def test_a_valid_sign_in_makes_a_passkey_session_and_records_the_count(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world)
    sessions_before = len(world.sessions)
    answer = _passkey_sign_in(client, auth, person.id.bytes, counter=7)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body['auth_method'] == 'passkey'
    assert body['user']['user_id'] == str(person.id)
    cookie = set_cookies(answer)[0]
    assert cookie.startswith(f'{SESSION_COOKIE}=')
    assert len(world.sessions) == sessions_before + 1
    [row] = store.of(person.user_key)
    assert (row.sign_count, row.last_used_at is not None) == (7, True)
    assert world.audit[-1]['kind'] == 'sign_in'
    assert world.audit[-1]['detail'] == {'method': 'passkey', 'passkey_id': str(row.id)}
    assert world.users[person.user_key].last_sign_in_at is not None


def test_a_passkey_sign_in_ends_the_session_it_was_made_with(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world)
    login = client.post(
        '/curation/auth/login',
        json={'email': person.email, 'password': PASSWORD},
        headers={'origin': LOCAL},
    )
    old = set_cookies(login)[0].split(';', 1)[0].split('=', 1)[1]
    served = _post(client, '/curation/auth/passkey/sign_in/options', old).json()
    assertion = auth.get(served['options'], user_handle=person.id.bytes, counter=9)
    answer = _post(
        client,
        '/curation/auth/passkey/sign_in/verify',
        old,
        flow_id=served['flow_id'],
        credential=assertion,
    )
    assert answer.status_code == 200, answer.text
    assert client.get('/curation/auth/session', headers=cookie_header(old)).status_code == 401
    new = set_cookies(answer)[0].split(';', 1)[0].split('=', 1)[1]
    assert client.get('/curation/auth/session', headers=cookie_header(new)).status_code == 200


def test_a_ceremony_signs_in_once(client: TestClient, world: World, store: Store) -> None:
    person, auth = _enrol(client, world)
    served = _post(client, '/curation/auth/passkey/sign_in/options').json()
    assertion = auth.get(served['options'], user_handle=person.id.bytes, counter=2)
    body = {'flow_id': served['flow_id'], 'credential': assertion}
    first = _post(client, '/curation/auth/passkey/sign_in/verify', **body)
    replay = _post(client, '/curation/auth/passkey/sign_in/verify', **body)
    assert (first.status_code, replay.status_code) == (200, 401)
    assert replay.json()['detail']['error'] == 'passkey_failed'
    assert _reasons(world) == ['ceremony']


def test_an_expired_ceremony_does_not_sign_in(
    client: TestClient, world: World, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    person, auth = _enrol(client, world)
    served = _post(client, '/curation/auth/passkey/sign_in/options').json()
    assertion = auth.get(served['options'], user_handle=person.id.bytes, counter=2)
    later = sessions.utc_now() + FLOW_TTL + dt.timedelta(seconds=1)
    monkeypatch.setattr(sessions, 'utc_now', lambda: later)
    answer = _post(
        client,
        '/curation/auth/passkey/sign_in/verify',
        flow_id=served['flow_id'],
        credential=assertion,
    )
    assert answer.status_code == 401


@pytest.mark.parametrize(
    ('overrides', 'reason'),
    [
        ({'rp_id': 'evil.test'}, 'verification'),
        ({'origin': 'http://localhost:9999'}, 'verification'),
        ({'verified': False}, 'verification'),
    ],
)
def test_an_assertion_for_another_relying_party_origin_or_without_verification_is_refused(
    client: TestClient, world: World, store: Store, overrides: dict[str, Any], reason: str
) -> None:
    person, auth = _enrol(client, world)
    answer = _passkey_sign_in(client, auth, person.id.bytes, counter=2, **overrides)
    assert answer.status_code == 401
    assert answer.json()['detail']['error'] == 'passkey_failed'
    assert _reasons(world) == [reason]
    assert SESSION_COOKIE not in ''.join(set_cookies(answer))
    assert store.of(person.user_key)[0].sign_count == 1


def test_a_count_that_goes_back_is_refused_audited_and_the_stored_count_stays(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world)
    assert _passkey_sign_in(client, auth, person.id.bytes, counter=9).status_code == 200
    answer = _passkey_sign_in(client, auth, person.id.bytes, counter=4)
    assert answer.status_code == 401
    failed = [e for e in world.audit if e['kind'] == 'sign_in_failed']
    assert [e['detail']['reason'] for e in failed] == ['counter']
    assert failed[0]['subject_user_key'] == person.user_key
    assert failed[0]['detail']['passkey_id'] == str(store.of(person.user_key)[0].id)
    assert store.of(person.user_key)[0].sign_count == 9


def test_the_library_words_a_count_that_did_not_rise_as_the_audit_reads_it() -> None:
    from webauthn import verify_authentication_response
    from webauthn.helpers.exceptions import InvalidAuthenticationResponse

    auth = SoftAuthenticator()
    served = {'challenge': bytes_to_base64url(b'c' * 32)}
    assertion = auth.get(served, user_handle=None, counter=3)
    with pytest.raises(InvalidAuthenticationResponse) as refused:
        verify_authentication_response(
            credential=assertion,
            expected_challenge=b'c' * 32,
            expected_rp_id='localhost',
            expected_origin=LOCAL,
            credential_public_key=auth._cose_key(),
            credential_current_sign_count=3,
        )
    assert passkeys.COUNTER_REFUSAL in str(refused.value)


def test_a_synced_passkey_that_always_counts_zero_signs_in_every_time(
    client: TestClient, world: World, store: Store
) -> None:
    person, token = _sign_in(client, world)
    auth = SoftAuthenticator(counter=0)
    assert _register(client, token, auth)[0].status_code == 200
    codes = [_passkey_sign_in(client, auth, person.id.bytes).status_code for _ in range(3)]
    assert codes == [200, 200, 200]
    assert _reasons(world) == []


def test_a_credential_answered_with_another_persons_user_handle_is_refused(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world)
    other = world.add_user()
    answer = _passkey_sign_in(client, auth, other.id.bytes, counter=2)
    assert answer.status_code == 401
    assert _reasons(world) == ['user_handle']
    missing = _passkey_sign_in(client, auth, None, counter=3)
    assert missing.status_code == 401
    assert person


def test_a_credential_nobody_has_registered_is_refused_without_naming_a_person(
    client: TestClient, world: World, store: Store
) -> None:
    stranger = SoftAuthenticator()
    answer = _passkey_sign_in(client, stranger, uuid.uuid4().bytes, counter=2)
    assert answer.status_code == 401
    assert [e['subject_user_key'] for e in world.audit if e['kind'] == 'sign_in_failed'] == [None]


@pytest.mark.parametrize('state', ['disabled', 'deleting', 'pending'])
def test_a_person_who_is_not_active_cannot_sign_in_with_a_passkey(
    client: TestClient, world: World, store: Store, state: str
) -> None:
    person, auth = _enrol(client, world)
    world.users[person.user_key] = replace(world.users[person.user_key], state=state)
    answer = _passkey_sign_in(client, auth, person.id.bytes, counter=2)
    assert answer.status_code == 401
    assert _reasons(world) == ['user_not_active']


def test_a_passkey_sign_in_is_not_offered_on_an_ip_address(
    client: TestClient, world: World, store: Store
) -> None:
    answer = _post(client, '/curation/auth/passkey/sign_in/options', origin='http://127.0.0.1:5184')
    assert answer.status_code == 403
    assert answer.json()['detail']['error'] == 'passkey_unavailable'


def test_the_sign_in_page_offers_a_passkey_by_the_origin_it_is_opened_on(
    client: TestClient, world: World, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offered(host: str) -> Any:
        answer = client.get('/curation/auth/status', headers={'host': host})
        return next(m for m in answer.json()['methods'] if m['method'] == 'passkey')

    assert offered('localhost:5184')['offered'] is True
    ip = offered('127.0.0.1:5184')
    assert ip['offered'] is False
    assert ip['reason_code'] == 'passkey_unavailable'
    monkeypatch.setenv('OP_PUBLIC_URL', LAN)
    account_settings.cache_clear()
    plain = client.get('/curation/auth/status', headers={'host': 'photos.example.test:5184'})
    assert next(m for m in plain.json()['methods'] if m['method'] == 'passkey')['offered'] is False
    named = client.get('/curation/auth/status', headers={'origin': LAN})
    assert next(m for m in named.json()['methods'] if m['method'] == 'passkey')['offered'] is True


def test_passkey_verification_is_counted_per_address(
    client: TestClient, world: World, store: Store
) -> None:
    codes = [
        _post(
            client,
            '/curation/auth/passkey/sign_in/verify',
            flow_id=str(uuid.uuid4()),
            credential={},
        ).status_code
        for _ in range(32)
    ]
    assert codes[:30] == [401] * 30
    assert codes[30] == 429


# --- step-up with a passkey ----------------------------------------------------------------

REAUTH = '/curation/auth/reauth/passkey'


def _stale(world: World) -> None:
    for row in world.sessions.values():
        row['reauth_at'] = NOW - dt.timedelta(minutes=30)


def _passkey_session(client: TestClient, world: World, auth: SoftAuthenticator, person: Any) -> str:
    answer = _passkey_sign_in(client, auth, person.id.bytes, counter=auth.counter + 1)
    assert answer.status_code == 200, answer.text
    return set_cookies(answer)[0].split(';', 1)[0].split('=', 1)[1]


def test_a_step_up_with_a_passkey_gives_a_fresh_window_and_a_new_token(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world)
    token = _passkey_session(client, world, auth, person)
    _stale(world)
    assert _post(client, f'{ACCOUNT}/options', token).status_code == 403
    served = _post(client, f'{REAUTH}/options', token).json()
    assert [base64url_to_bytes(c['id']) for c in served['options']['allowCredentials']] == [
        auth.credential_id
    ]
    assertion = auth.get(served['options'], user_handle=None, counter=3)
    done = _post(client, f'{REAUTH}/verify', token, flow_id=served['flow_id'], credential=assertion)
    assert done.status_code == 204, done.text
    fresh = set_cookies(done)[0].split(';', 1)[0].split('=', 1)[1]
    assert fresh != token
    assert _post(client, f'{ACCOUNT}/options', fresh).status_code == 200
    assert client.get('/curation/auth/session', headers=cookie_header(token)).status_code == 401
    assert world.audit[-1]['kind'] == 'reauth'
    assert world.audit[-1]['detail']['method'] == 'passkey'


def test_a_step_up_with_a_count_that_went_back_is_refused_and_audited(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world)
    token = _passkey_session(client, world, auth, person)
    served = _post(client, f'{REAUTH}/options', token).json()
    assertion = auth.get(served['options'], user_handle=None, counter=1)
    answer = _post(
        client, f'{REAUTH}/verify', token, flow_id=served['flow_id'], credential=assertion
    )
    assert answer.status_code == 401
    assert answer.json()['detail']['error'] == 'passkey_failed'
    refused = world.audit[-1]
    assert (refused['kind'], refused['outcome'], refused['detail']['reason']) == (
        'reauth',
        'refused',
        'counter',
    )


def test_a_step_up_with_another_persons_passkey_is_refused(
    client: TestClient, world: World, store: Store
) -> None:
    _, theirs = _enrol(client, world)
    mine, my_auth = _enrol(client, world)
    token = _passkey_session(client, world, my_auth, mine)
    served = _post(client, f'{REAUTH}/options', token).json()
    assertion = theirs.get(served['options'], user_handle=None, counter=5)
    answer = _post(
        client, f'{REAUTH}/verify', token, flow_id=served['flow_id'], credential=assertion
    )
    assert answer.status_code == 401
    assert world.audit[-1]['detail']['reason'] == 'unknown_credential'


def test_a_ceremony_of_another_session_cannot_confirm_this_one(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world)
    one = _passkey_session(client, world, auth, person)
    other = _passkey_session(client, world, auth, person)
    served = _post(client, f'{REAUTH}/options', one).json()
    assertion = auth.get(served['options'], user_handle=None, counter=9)
    answer = _post(
        client, f'{REAUTH}/verify', other, flow_id=served['flow_id'], credential=assertion
    )
    assert answer.status_code == 401


def test_a_person_without_a_passkey_gets_no_step_up_ceremony(
    client: TestClient, world: World, store: Store
) -> None:
    _, token = _sign_in(client, world)
    assert _post(client, f'{REAUTH}/options', token).status_code == 400


def test_the_step_up_routes_need_a_signed_in_session(
    client: TestClient, world: World, store: Store
) -> None:
    assert _post(client, f'{REAUTH}/options').status_code == 401


# --- the person's list -----------------------------------------------------------------------


def test_the_list_holds_only_the_persons_own_passkeys_oldest_first_in_pages(
    client: TestClient, world: World, store: Store
) -> None:
    person, token = _sign_in(client, world)
    for _ in range(3):
        assert _register(client, token, SoftAuthenticator())[0].status_code == 200
    _enrol(client, world)
    page = client.get(f'{ACCOUNT}?limit=2', headers=cookie_header(token)).json()
    assert len(page['passkeys']) == 2
    assert page['next_cursor'] is not None
    rest = client.get(
        f'{ACCOUNT}?limit=2&cursor={page["next_cursor"]}', headers=cookie_header(token)
    ).json()
    assert len(rest['passkeys']) == 1
    assert rest['next_cursor'] is None
    ids = {p['passkey_id'] for p in page['passkeys'] + rest['passkeys']}
    assert ids == {str(p.id) for p in store.of(person.user_key)}


def test_a_garbage_cursor_is_refused(client: TestClient, world: World, store: Store) -> None:
    _, token = _sign_in(client, world)
    answer = client.get(f'{ACCOUNT}?cursor=nonsense', headers=cookie_header(token))
    assert answer.status_code == 400
    assert answer.json()['detail']['error'] == 'cursor_invalid'


def test_a_synced_passkey_is_labelled_in_words(
    client: TestClient, world: World, store: Store
) -> None:
    person, token = _sign_in(client, world)
    assert _register(client, token, SoftAuthenticator())[0].json()['synced_label'] is None
    row = store.of(person.user_key)[0]
    store.passkeys[row.passkey_key] = replace(row, backed_up=True)
    listed = client.get(ACCOUNT, headers=cookie_header(token)).json()['passkeys'][0]
    assert listed['synced_label'] == 'Synced across your devices'


def test_the_passkey_page_serves_the_help_on_synced_passkeys(
    client: TestClient, world: World, store: Store
) -> None:
    """The screen shows the sentence; it does not word it (the page model and ``PASSKEY_WORDS``)."""
    _, token = _sign_in(client, world)
    page = client.get(ACCOUNT, headers=cookie_header(token)).json()
    assert page['sync_help'] == PASSKEY_WORDS['sync_help']
    assert 'other devices' in page['sync_help']


def test_a_passkey_is_renamed_by_its_owner_only(
    client: TestClient, world: World, store: Store
) -> None:
    person, token = _sign_in(client, world)
    mine = _register(client, token, SoftAuthenticator())[0].json()['passkey_id']
    other, other_token = _sign_in(client, world)
    headers = cookie_header(token) | {'origin': LOCAL}
    renamed = client.patch(f'{ACCOUNT}/{mine}', json={'name': 'Anna laptop'}, headers=headers)
    assert renamed.status_code == 200
    assert renamed.json()['name'] == 'Anna laptop'
    theirs = client.patch(
        f'{ACCOUNT}/{mine}',
        json={'name': 'mine now'},
        headers=cookie_header(other_token) | {'origin': LOCAL},
    )
    assert theirs.status_code == 404
    assert store.of(person.user_key)[0].name == 'Anna laptop'
    assert other
    assert (
        client.patch(f'{ACCOUNT}/not-an-id', json={'name': 'x'}, headers=headers).status_code == 404
    )
    assert client.patch(f'{ACCOUNT}/{mine}', json={'name': ''}, headers=headers).status_code == 422


# --- removal ---------------------------------------------------------------------------------


def _delete(client: TestClient, token: str, passkey_id: str) -> Any:
    return client.delete(
        f'{ACCOUNT}/{passkey_id}', headers=cookie_header(token) | {'origin': LOCAL}
    )


def test_removing_a_passkey_needs_a_fresh_step_up_and_is_audited(
    client: TestClient, world: World, store: Store
) -> None:
    person, token = _sign_in(client, world)
    mine = _register(client, token, SoftAuthenticator())[0].json()['passkey_id']
    _stale(world)
    refused = _delete(client, token, mine)
    assert refused.status_code == 403
    assert refused.json()['detail']['error'] == 'reauth_required'
    assert len(store.of(person.user_key)) == 1
    for row in world.sessions.values():
        row['reauth_at'] = (
            sessions.utc_now()
        )  # NOW is the import time: a slow run would be past the window
    assert _delete(client, token, mine).status_code == 204
    assert store.of(person.user_key) == []
    assert world.audit[-1]['kind'] == 'passkey_removed'
    assert world.audit[-1]['detail'] == {'passkey_id': mine}


def test_the_only_way_to_sign_in_cannot_be_removed(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world, passwordless=True)
    token = _passkey_session(client, world, auth, person)
    only = str(store.of(person.user_key)[0].id)
    answer = _delete(client, token, only)
    assert answer.status_code == 409
    assert answer.json()['detail']['error'] == 'last_sign_in_method'
    assert len(store.of(person.user_key)) == 1


def test_a_passkey_can_go_when_another_passkey_or_a_password_remains(
    client: TestClient, world: World, store: Store
) -> None:
    person, auth = _enrol(client, world, passwordless=True)
    token = _passkey_session(client, world, auth, person)
    second = _register(client, token, SoftAuthenticator())[0].json()['passkey_id']
    assert _delete(client, token, second).status_code == 204
    with_password, with_token = _sign_in(client, world)
    only = _register(client, with_token, SoftAuthenticator())[0].json()['passkey_id']
    assert _delete(client, with_token, only).status_code == 204
    assert with_password


def test_a_disabled_password_sign_in_does_not_count_as_a_way_in(
    client: TestClient, world: World, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    person, token = _sign_in(client, world)
    only = _register(client, token, SoftAuthenticator())[0].json()['passkey_id']
    monkeypatch.setenv('OP_PASSWORD_SIGN_IN', 'false')
    account_settings.cache_clear()
    assert _delete(client, token, only).status_code == 409
    assert len(store.of(person.user_key)) == 1


def test_another_persons_passkey_cannot_be_removed(
    client: TestClient, world: World, store: Store
) -> None:
    mine, my_token = _sign_in(client, world)
    _, theirs = _sign_in(client, world)
    target = _register(client, theirs, SoftAuthenticator())[0].json()['passkey_id']
    assert _delete(client, my_token, target).status_code == 404
    assert len(store.passkeys) == 1
    assert mine
    assert _delete(client, my_token, str(uuid.uuid4())).status_code == 404

"""The Google sign-in: the consent address, the one-time state, the code exchange and the refusals.

Google's endpoints are a recorded fake (``_calendar_fakes.GoogleWorld``): ``google-auth-oauthlib`` and
``google-auth`` run for real, PKCE included, and any address the fake does not know fails the test, so
nothing here reaches the network. The account rows are a dict (the SQL is the database tests').
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, quote, urlsplit

import pytest
from _calendar_fakes import (
    BOTH,
    CANARIES,
    CERTS_URL,
    CODE,
    LIST_URL,
    NO_SESSION,
    PROJECT,
    REFRESH_TOKEN,
    SCOPE_EVENTS,
    SCOPE_LIST,
    SLUG,
    TOKEN_URL,
    FakeRepo,
    FakeTx,
    GoogleWorld,
    install_grants,
    secrets_folder,
)
from fixtures.fake_valkey import FakeValkey
from structlog.testing import capture_logs

from src.core.exceptions import RequestRejectedError
from src.core.request_origin import Origin
from src.services.library.calendar import accounts, google_auth, secrets as calendar_secrets


if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class World:
    key: bytes
    google: GoogleWorld
    valkey: FakeValkey
    repo: FakeRepo
    tx: FakeTx
    tx_open_at_google: list[bool]

    def start(self, account_id: str | None = None):
        return asyncio.run(accounts.start_google(NO_SESSION, PROJECT, SLUG, account_id))

    def complete(self, url: str, slug: str = SLUG):
        return asyncio.run(accounts.complete_google(NO_SESSION, PROJECT, slug, url))

    def back(self, state: str, **extra: str) -> str:
        parts = {'state': state, 'code': CODE, 'scope': BOTH, **extra}
        return 'http://127.0.0.1:5184/?' + '&'.join(f'{k}={quote(v)}' for k, v in parts.items())


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    key = secrets_folder(tmp_path, monkeypatch)
    valkey, repo, tx = FakeValkey(), FakeRepo(), FakeTx()
    google = GoogleWorld().install(monkeypatch)
    seen: list[bool] = []
    google.on_call = lambda _call: seen.append(tx.open)
    monkeypatch.setattr(google_auth, 'valkey_client', valkey)
    monkeypatch.setattr(accounts, 'repo', repo)
    monkeypatch.setattr(accounts, 'project_tx', tx)
    install_grants(monkeypatch, repo)
    return World(key, google, valkey, repo, tx, seen)


def refusal(call, *args) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as caught:
        call(*args)
    return caught.value


def code_of(error: RequestRejectedError) -> tuple[int, str]:
    return error.status_code, error.detail['error']


# --- start -----------------------------------------------------------------------------


def test_start_keeps_a_slug_dot_random_state_and_the_verifier_for_ten_minutes(world: World) -> None:
    started = world.start()
    slug, dot, random_part = started.state.partition('.')
    assert (slug, dot) == (SLUG, '.')
    assert len(random_part) >= 43  # 32 random bytes, URL-safe
    (key,) = world.valkey.store
    assert world.valkey.ttl[key] == 600
    kept = json.loads(world.valkey.store[key])
    assert kept['slug'] == SLUG
    assert kept['account_id'] is None
    assert world.google.calls == []  # building the address needs no call to Google


def test_the_consent_address_asks_for_offline_access_with_an_s256_challenge(world: World) -> None:
    started = world.start()
    query = {k: v[0] for k, v in parse_qs(urlsplit(started.authorization_url).query).items()}
    verifier = json.loads(next(iter(world.valkey.store.values())))['verifier']
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=')
    assert query['code_challenge_method'] == 'S256'
    assert query['code_challenge'] == challenge.decode()
    assert query['access_type'] == 'offline'
    assert query['prompt'] == 'consent'
    assert query['state'] == started.state
    assert set(query['scope'].split()) == {'openid', SCOPE_LIST, SCOPE_EVENTS}
    assert query['redirect_uri'] == started.redirect_uri == 'http://127.0.0.1:5184/'
    assert query['client_id'] == 'abc.apps.googleusercontent.com'
    assert query['response_type'] == 'code'


def test_the_redirect_uses_the_cropwright_port(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_CROPWRIGHT_PORT', '5999')
    assert world.start().redirect_uri == 'http://127.0.0.1:5999/'


@pytest.mark.parametrize(
    ('host', 'hint'),
    [
        ('localhost', 'loopback'),
        ('127.0.0.1', 'loopback'),
        ('laptop.example.org', 'paste'),
        ('192.168.1.7', 'paste'),
    ],
)
def test_the_hint_says_paste_when_the_browser_is_on_another_machine(
    world: World, monkeypatch: pytest.MonkeyPatch, host: str, hint: str
) -> None:
    monkeypatch.setattr(google_auth, 'current_origin', lambda: Origin('http', host))
    assert world.start().browser_hint == hint


def test_start_fails_closed_without_a_client_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: World
) -> None:
    (tmp_path / 'google_oauth_client.json').unlink()
    assert code_of(refusal(world.start)) == (409, 'google_client_missing')
    assert world.valkey.store == {}


def test_start_fails_closed_without_a_usable_token_key(tmp_path: Path, world: World) -> None:
    (tmp_path / 'token_key').unlink()
    assert code_of(refusal(world.start)) == (503, 'calendar_secrets_unavailable')
    assert world.valkey.store == {}


def test_start_answers_503_when_the_state_store_is_down(world: World) -> None:
    world.valkey.down = True
    assert code_of(refusal(world.start)) == (503, 'calendar_state_unavailable')


def test_start_with_an_account_id_reconnects_that_account(world: World) -> None:
    row = world.repo.put_account()
    world.start(str(row.account_id))
    assert json.loads(next(iter(world.valkey.store.values())))['account_id'] == str(row.account_id)


@pytest.mark.parametrize('make', ['unknown', 'not-a-uuid', 'ics'])
def test_a_reconnect_of_nothing_or_of_a_non_google_account_is_a_404(
    world: World, make: str
) -> None:
    wanted = {
        'unknown': str(uuid.uuid4()),
        'not-a-uuid': 'not-a-uuid',
        'ics': str(world.repo.put_account('holidays', provider='ics_file').account_id),
    }[make]
    assert code_of(refusal(world.start, wanted)) == (404, 'not_found')
    assert world.valkey.store == {}


# --- complete --------------------------------------------------------------------------


def test_complete_exchanges_the_code_with_the_verifier_and_stores_only_a_sealed_refresh_token(
    world: World,
) -> None:
    started = world.start()
    verifier = json.loads(next(iter(world.valkey.store.values())))['verifier']
    account = world.complete(world.back(started.state))
    token_call = next(c for c in world.google.calls if c.url == TOKEN_URL)
    assert token_call.form['code'] == CODE
    assert token_call.form['code_verifier'] == verifier
    assert token_call.timeout is not None  # every call to Google is bounded
    assert (account.provider, account.status, account.display_name) == (
        'google',
        'active',
        'anna@example.org',
    )
    ((ciphertext, key_id),) = world.repo.secrets.values()
    assert ciphertext is not None
    assert REFRESH_TOKEN.encode() not in ciphertext
    assert key_id == calendar_secrets.key_fingerprint(world.key)
    assert calendar_secrets.unseal(ciphertext) == REFRESH_TOKEN
    (calendars,) = world.repo.sources.values()
    assert set(calendars) == {'anna@example.org', 'family@group.calendar.google.com'}
    assert world.repo.scopes[1] == sorted(['openid', SCOPE_LIST, SCOPE_EVENTS])


def test_the_access_token_is_never_stored(world: World) -> None:
    world.complete(world.back(world.start().state))
    stored = repr(world.repo.__dict__)
    assert 'ya29' not in stored
    assert 'ACCESS-TOKEN' not in stored


def test_a_pasted_address_from_another_browser_is_completed_the_same_way(world: World) -> None:
    started = world.start()
    pasted = f'http://localhost:5184/?state={started.state}&code={quote(CODE)}&scope={quote(BOTH)}'
    assert world.complete(pasted).status == 'active'


def test_no_database_transaction_is_open_while_google_is_called(world: World) -> None:
    world.complete(world.back(world.start().state))
    assert world.google.calls, 'the fake saw no call; the test proves nothing'
    assert world.tx_open_at_google == [False] * len(world.google.calls)
    assert world.tx.opened >= 1  # and the rows were written in a transaction of their own


def test_a_state_is_read_once(world: World) -> None:
    started = world.start()
    url = world.back(started.state)
    world.complete(url)
    assert code_of(refusal(world.complete, url)) == (400, 'oauth_state_invalid')
    exchanges = [c for c in world.google.calls if c.form.get('grant_type') == 'authorization_code']
    assert len(exchanges) == 1


def test_an_invented_or_expired_state_is_refused_without_calling_google(world: World) -> None:
    assert code_of(refusal(world.complete, world.back(f'{SLUG}.never-issued'))) == (
        400,
        'oauth_state_invalid',
    )
    assert world.google.calls == []


def test_a_state_of_another_project_is_refused_and_not_burnt(world: World) -> None:
    started = world.start()
    assert code_of(refusal(world.complete, world.back(started.state), 'other')) == (
        400,
        'oauth_state_invalid',
    )
    assert started.state.split('.')[0] == SLUG
    assert (
        world.complete(world.back(started.state)).status == 'active'
    )  # still valid for its own project


def test_an_address_without_a_state_is_refused(world: World) -> None:
    assert code_of(refusal(world.complete, 'http://127.0.0.1:5184/?code=abc')) == (
        400,
        'oauth_state_invalid',
    )
    assert code_of(refusal(world.complete, 'nonsense')) == (400, 'oauth_state_invalid')


def test_a_missing_scope_in_the_address_is_refused_before_the_exchange(world: World) -> None:
    started = world.start()
    url = world.back(started.state, scope=SCOPE_LIST)
    assert code_of(refusal(world.complete, url)) == (400, 'oauth_scope_missing')
    assert world.google.calls == []
    assert world.repo.rows == {}


def test_a_missing_scope_in_the_token_answer_revokes_the_grant_and_refuses(world: World) -> None:
    world.google.granted = SCOPE_LIST
    started = world.start()
    url = f'http://127.0.0.1:5184/?state={started.state}&code={quote(CODE)}'  # no scope in the address
    assert code_of(refusal(world.complete, url)) == (400, 'oauth_scope_missing')
    assert world.google.revoked == [REFRESH_TOKEN]
    assert world.repo.rows == {}


def test_a_cancelled_sign_in_is_refused_as_cancelled_and_its_state_is_spent(world: World) -> None:
    started = world.start()
    cancelled = f'http://127.0.0.1:5184/?error=access_denied&state={started.state}'
    assert code_of(refusal(world.complete, cancelled)) == (400, 'oauth_cancelled')
    assert world.valkey.store == {}
    assert world.google.calls == []
    assert world.repo.rows == {}


def test_google_refusing_the_code_is_a_502_and_nothing_is_stored(world: World) -> None:
    world.google.token_error = 'invalid_grant'
    started = world.start()
    assert code_of(refusal(world.complete, world.back(started.state))) == (
        502,
        'oauth_exchange_failed',
    )
    assert world.repo.rows == {}


def test_a_token_answer_without_a_refresh_token_is_refused(world: World) -> None:
    world.google.refresh_token = None
    started = world.start()
    assert code_of(refusal(world.complete, world.back(started.state))) == (
        502,
        'oauth_exchange_failed',
    )
    assert world.repo.rows == {}


def test_complete_fails_closed_when_the_token_key_is_gone(tmp_path: Path, world: World) -> None:
    started = world.start()
    (tmp_path / 'token_key').unlink()
    assert code_of(refusal(world.complete, world.back(started.state))) == (
        503,
        'calendar_secrets_unavailable',
    )
    assert world.google.calls == []  # no grant is asked for that nothing could seal


def test_signing_in_again_to_the_same_google_account_reuses_the_account(world: World) -> None:
    first = world.complete(world.back(world.start().state))
    second = world.complete(world.back(world.start().state))
    assert first.account_id == second.account_id
    assert len(world.repo.rows) == 1


# --- identity: the OpenID subject --------------------------------------------------------


def test_the_consent_address_asks_for_openid_so_google_sends_the_subject(world: World) -> None:
    address = world.start().authorization_url
    scopes = parse_qs(urlsplit(address).query)['scope'][0].split()
    assert 'openid' in scopes


def test_the_account_is_the_openid_subject_so_a_changed_address_is_the_same_account(
    world: World,
) -> None:
    first = world.complete(world.back(world.start().state))
    world.google.calendars[0]['id'] = 'anna.new@example.org'  # same person, the address changed
    second = world.complete(world.back(world.start().state))
    assert second.account_id == first.account_id
    assert second.display_name == 'anna.new@example.org'
    assert len(world.repo.rows) == 1


def test_two_people_with_no_primary_calendar_are_two_accounts_not_one(world: World) -> None:
    world.google.calendars = [{'id': 'x@group', 'summary': 'Shared', 'timeZone': 'UTC'}]
    first = world.complete(world.back(world.start().state))
    world.google.subject = 'sub-someone-else'
    second = world.complete(world.back(world.start().state))
    assert first.account_id != second.account_id
    assert len(world.repo.rows) == 2


@pytest.mark.parametrize(
    'fault', ['wrong_key', 'wrong_audience', 'wrong_issuer', 'expired', 'no_subject']
)
def test_an_id_token_google_would_not_vouch_for_is_refused_and_nothing_is_stored(
    world: World, fault: str
) -> None:
    world.google.id_token_fault = fault
    started = world.start()
    assert code_of(refusal(world.complete, world.back(started.state))) == (
        502,
        'oauth_exchange_failed',
    )
    assert world.repo.rows == {}
    assert LIST_URL not in world.google.urls()


def test_a_token_answer_without_an_id_token_is_refused(world: World) -> None:
    world.google.send_id_token = False
    started = world.start()
    assert code_of(refusal(world.complete, world.back(started.state))) == (
        502,
        'oauth_exchange_failed',
    )
    assert world.repo.rows == {}


def test_the_id_token_is_checked_against_googles_certificates_with_a_timeout(
    world: World,
) -> None:
    world.complete(world.back(world.start().state))
    (fetch,) = [c for c in world.google.calls if c.url == CERTS_URL]
    assert fetch.timeout is not None


# --- reconnect -------------------------------------------------------------------------


def test_a_reconnect_replaces_the_secret_and_makes_the_account_active_again(world: World) -> None:
    row = world.repo.put_account(status='needs_reauth')
    world.repo.secrets[row.account_key] = (b'old', 'oldkeyid0000000')
    started = world.start(str(row.account_id))
    done = world.complete(world.back(started.state))
    assert done.account_id == str(row.account_id)
    assert done.status == 'active'
    ciphertext, key_id = world.repo.secrets[row.account_key]
    assert calendar_secrets.unseal(ciphertext or b'') == REFRESH_TOKEN
    assert key_id == calendar_secrets.key_fingerprint(world.key)
    assert len(world.repo.rows) == 1


def test_a_reconnect_signed_in_as_another_google_account_is_refused_and_revoked(
    world: World,
) -> None:
    row = world.repo.put_account(name='bea@example.org', status='needs_reauth')
    started = world.start(str(row.account_id))
    assert code_of(refusal(world.complete, world.back(started.state))) == (
        409,
        'oauth_account_mismatch',
    )
    assert world.google.revoked == [REFRESH_TOKEN]
    assert world.repo.rows[row.account_key].status == 'needs_reauth'
    assert row.account_key not in world.repo.secrets


# --- a revoke ends every grant of the person, so it is never sent while another account holds one ---


def _connected(world: World, email: str) -> int:
    """A stored, working account of ``email`` (it holds a grant at Google); its key."""
    row = world.repo.put_account(name=email)
    world.repo.put_grant(row)
    return row.account_key


def test_a_reconnect_signed_in_as_a_connected_account_leaves_that_grant_alive(
    world: World,
) -> None:
    row = world.repo.put_account(name='anna@example.org', status='needs_reauth')
    bea = _connected(world, 'bea@example.org')
    world.google.as_person('bea@example.org')
    started = world.start(str(row.account_id))
    assert code_of(refusal(world.complete, world.back(started.state))) == (
        409,
        'oauth_account_mismatch',
    )
    assert world.google.revoked == []  # Google's revoke would have ended bea's connection too
    assert world.repo.secrets[bea][0] is not None
    assert world.repo.rows[bea].status == 'active'


def test_a_missing_scope_for_a_connected_account_leaves_that_grant_alive(world: World) -> None:
    anna = _connected(world, 'anna@example.org')
    world.google.granted = f'openid {SCOPE_LIST}'
    started = world.start()
    url = f'http://127.0.0.1:5184/?state={started.state}&code={quote(CODE)}'
    assert code_of(refusal(world.complete, url)) == (400, 'oauth_scope_missing')
    assert world.google.revoked == []
    assert world.repo.secrets[anna][0] is not None


@pytest.mark.parametrize(('held', 'revoked'), [(True, []), (False, [REFRESH_TOKEN])])
def test_a_failure_after_the_exchange_revokes_the_new_grant_only_when_no_account_holds_the_person(
    world: World, monkeypatch: pytest.MonkeyPatch, held: bool, revoked: list[str]
) -> None:
    if held:
        _connected(world, 'anna@example.org')

    async def store_fails(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError('the database went away')

    monkeypatch.setattr(world.repo, 'upsert_google_account', store_fails)
    started = world.start()
    with pytest.raises(RuntimeError):
        world.complete(world.back(started.state))
    assert world.google.revoked == revoked


@pytest.mark.parametrize(('held', 'revoked'), [(False, [REFRESH_TOKEN]), (True, [])])
def test_a_cancel_between_the_exchange_and_the_store_revokes_the_fresh_grant_unless_held(
    world: World, monkeypatch: pytest.MonkeyPatch, held: bool, revoked: list[str]
) -> None:
    if held:
        _connected(world, 'anna@example.org')
    storing = asyncio.Event()

    async def hangs_in_the_store(*_args: object, **_kwargs: object) -> None:
        storing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(world.repo, 'upsert_google_account', hangs_in_the_store)
    state = world.start().state

    async def cancelled_mid_store() -> None:
        task = asyncio.create_task(
            accounts.complete_google(NO_SESSION, PROJECT, SLUG, world.back(state))
        )
        await storing.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancelled_mid_store())
    assert world.google.revoked == revoked


def test_when_the_lookup_cannot_answer_no_revoke_is_sent(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import OperationalError

    async def lookup_fails(*_args: object, **_scope: object) -> bool:
        raise OperationalError('select', {}, OSError('connection lost'))

    monkeypatch.setattr(world.repo, 'subject_is_held', lookup_fails)
    world.google.granted = f'openid {SCOPE_LIST}'
    started = world.start()
    url = f'http://127.0.0.1:5184/?state={started.state}&code={quote(CODE)}'
    assert code_of(refusal(world.complete, url)) == (400, 'oauth_scope_missing')
    assert world.google.revoked == []  # not knowing is no reason to revoke


# --- the list ---------------------------------------------------------------------------


def test_the_list_says_whether_the_google_client_is_set_up(tmp_path: Path, world: World) -> None:
    world.repo.put_account()
    listed = asyncio.run(accounts.list_accounts(NO_SESSION, PROJECT))
    assert listed.google_client_configured is True
    assert [a.display_name for a in listed.accounts] == ['anna@example.org']
    (tmp_path / 'google_oauth_client.json').unlink()
    assert (
        asyncio.run(accounts.list_accounts(NO_SESSION, PROJECT)).google_client_configured is False
    )


# --- nothing secret in a log ------------------------------------------------------------


def _every_secret(world: World) -> list[str]:
    verifier = [json.loads(v)['verifier'] for v in world.valkey.store.values()]
    return [*CANARIES, *verifier, world.key.decode(), 'desktop-secret']


def test_no_secret_reaches_a_log_on_the_way_in_or_out(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    with capture_logs() as structured:
        started = world.start()
        secrets_to_hide = _every_secret(world)
        world.complete(world.back(started.state))
    seen = caplog.text + json.dumps(structured, default=str)
    assert structured or caplog.text, 'nothing was logged; the test proves nothing'
    for secret in secrets_to_hide:
        assert secret not in seen


@pytest.mark.parametrize('failure', ['token_error', 'no_state', 'scope', 'cancel'])
def test_no_secret_reaches_a_log_when_a_sign_in_fails(
    world: World, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    caplog.set_level(logging.DEBUG)
    started = world.start()
    secrets_to_hide = _every_secret(world)
    url = {
        'token_error': world.back(started.state),
        'no_state': world.back(f'{SLUG}.unknown'),
        'scope': world.back(started.state, scope=SCOPE_LIST),
        'cancel': f'http://127.0.0.1:5184/?error=access_denied&state={started.state}&code={CODE}',
    }[failure]
    world.google.token_error = 'invalid_grant' if failure == 'token_error' else None
    with capture_logs() as structured:
        refusal(world.complete, url)
    seen = caplog.text + json.dumps(structured, default=str)
    for secret in secrets_to_hide:
        assert secret not in seen

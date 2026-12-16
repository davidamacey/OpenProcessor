"""Single sign-on end to end against a fake provider (no database, no socket).

The real app answers ``/curation/auth/oidc/...``; the provider is ``_oidc_provider.FakeProvider`` (its own key
pair, discovery document and token endpoint behind ``httpx2.MockTransport``) and the statements run on the
in-memory fakes of ``_oidc_fakes``. Tokens are signed locally with joserfc. The statements themselves are
proven on PostgreSQL in ``tests/db/test_accounts_plans.py`` (``-m db``).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from _full_app import full_app
from _oidc_fakes import OidcWorld, install_oidc
from _oidc_provider import CLIENT_ID, CLIENT_SECRET, ISSUER, FakeProvider, other_rsa_key
from _world import PASSWORD
from fastapi.testclient import TestClient

from src.config.accounts import account_settings
from src.domain.access import SESSION_COOKIE
from src.services.accounts import oidc, oidc_provider


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from _world import World
    from httpx2 import Response

    from src.domain.account_records import UserRecord

pytestmark = pytest.mark.real_auth

START = '/curation/auth/oidc/start'
CALLBACK = '/curation/auth/oidc/callback'


@dataclass
class Sso:
    state: OidcWorld
    provider: FakeProvider
    client: TestClient

    @property
    def world(self) -> World:
        return self.state.world

    def begin(self, return_to: str | None = None) -> tuple[Response, str | None]:
        """Press the button: the answer and the browser secret in the flow cookie."""
        params = {} if return_to is None else {'return_to': return_to}
        reply = self.client.get(START, params=params, follow_redirects=False)
        return reply, _cookie(reply, oidc.FLOW_COOKIE)

    def finish(
        self,
        code: str,
        state: str,
        browser: str | None,
        extra: dict[str, str] | None = None,
    ) -> Response:
        headers = {} if browser is None else {'cookie': f'{oidc.FLOW_COOKIE}={browser}'}
        return self.client.get(
            CALLBACK,
            params={'code': code, 'state': state, **(extra or {})},
            headers=headers,
            follow_redirects=False,
        )

    def sign_in(
        self,
        *,
        subject: str = 'subject-1',
        claims: dict[str, Any] | None = None,
        return_to: str | None = None,
        **kwargs: Any,
    ) -> Response:
        reply, browser = self.begin(return_to)
        assert reply.status_code == 303
        code, state = self.provider.authorize(
            reply.headers['location'], subject=subject, claims=claims, **kwargs
        )
        return self.finish(code, state, browser)


def _cookie(reply: Response, name: str) -> str | None:
    for header in reply.headers.get_list('set-cookie'):
        first = header.split(';', 1)[0]
        if first.startswith(f'{name}='):
            return first.split('=', 1)[1] or None
    return None


def _error(reply: Response) -> str | None:
    location = reply.headers.get('location', '')
    return parse_qs(urlsplit(location).query).get('error', [None])[0]


@pytest.fixture
def sso(world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Sso]:
    secret = tmp_path / 'client_secret'
    secret.write_text(CLIENT_SECRET, encoding='utf-8')
    for name, value in {
        'OP_OIDC_CLIENT_SECRET_FILE': str(secret),
        'OP_PUBLIC_URL': 'https://photos.example.test:5184',
    }.items():
        monkeypatch.setenv(name, value)
    world.sign_in_is(oidc_issuer=ISSUER, oidc_client_id=CLIENT_ID)
    account_settings.cache_clear()
    oidc_provider.clear_cache()
    state = install_oidc(world, monkeypatch)
    fake = FakeProvider()
    monkeypatch.setattr(
        oidc_provider, '_http_options', lambda: {'transport': httpx2.MockTransport(fake.handler)}
    )
    yield Sso(state, fake, TestClient(full_app(), raise_server_exceptions=False))
    account_settings.cache_clear()
    oidc_provider.clear_cache()


def _people(sso: Sso) -> list[str]:
    return [u.email or '' for u in sso.world.users.values()]


def _signed_in_methods(sso: Sso) -> list[str]:
    return [row['auth_method'] for row in sso.world.sessions.values()]


# --- start ---------------------------------------------------------------------------------


def test_start_sends_the_browser_to_the_provider_and_binds_the_flow_to_it(sso: Sso) -> None:
    reply, browser = sso.begin(return_to='/library/photos?x=1')
    assert reply.status_code == 303
    parts = urlsplit(reply.headers['location'])
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    assert f'{parts.scheme}://{parts.netloc}{parts.path}' == f'{ISSUER}/authorize'
    assert query['code_challenge_method'] == 'S256'
    assert len(query['state']) >= 43
    assert len(query['nonce']) >= 43
    assert browser is not None
    assert browser != query['state']
    cookie = next(
        c for c in reply.headers.get_list('set-cookie') if c.startswith('__Host-op_flow=')
    )
    for part in ('Secure', 'HttpOnly', 'Max-Age=300', 'Path=/', 'SameSite=lax'):
        assert part.lower() in cookie.lower()
    (flow,) = sso.state.flows
    assert flow['kind'] == 'oidc_sign_in'
    assert flow['return_to'] == '/library/photos?x=1'
    assert flow['token_sha256'] == hashlib.sha256(query['state'].encode()).digest()
    assert flow['browser_sha256'] == hashlib.sha256(browser.encode()).digest()
    assert flow['nonce'] == query['nonce']
    assert query['state'] not in {str(flow['id']), flow['nonce']}


@pytest.mark.parametrize(
    'return_to',
    [
        'https://evil.test/x',
        '//evil.test',
        '/\\evil.test',
        'relative',
        '/a b',
        '/x\n',
        'javascript:1',
    ],
)
def test_a_return_to_that_is_not_a_relative_path_becomes_the_root(sso: Sso, return_to: str) -> None:
    sso.begin(return_to=return_to)
    assert sso.state.flows[0]['return_to'] == '/'


def test_start_with_single_sign_on_off_goes_to_the_sign_in_page_with_the_reason(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    sso.world.sign_in_is(oidc_issuer=None)
    reply, _ = sso.begin()
    assert reply.status_code == 303
    assert reply.headers['location'] == '/login?error=oidc_not_configured'
    assert sso.state.flows == []


def test_start_with_a_provider_that_is_down_goes_to_the_sign_in_page(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('down')

    monkeypatch.setattr(
        oidc_provider, '_http_options', lambda: {'transport': httpx2.MockTransport(down)}
    )
    reply, _ = sso.begin()
    assert _error(reply) == 'oidc_failed'
    assert sso.state.flows == []


# --- the round trip ------------------------------------------------------------------------


def test_a_new_provider_person_is_created_signed_in_and_sent_back(sso: Sso) -> None:
    reply = sso.sign_in(subject='alice', return_to='/library/photos', claims={'name': 'Alice A'})
    assert reply.status_code == 303
    assert reply.headers['location'] == '/library/photos'
    assert _cookie(reply, SESSION_COOKIE)
    assert _signed_in_methods(sso) == ['oidc']
    (person,) = sso.world.users.values()
    assert (person.email, person.role, person.state, person.display_name) == (
        'alice@example.test',
        'user',
        'active',
        'Alice A',
    )
    assert sso.state.extra.oidc[person.user_key] == (ISSUER, 'alice')
    assert sso.state.session_issuers == {1: ISSUER}
    assert sso.world.kinds() == ['user_created', 'sign_in']
    assert sso.world.audit[-1]['detail'] == {'method': 'oidc', 'created': True, 'linked': False}
    assert 'alice' not in str(sso.world.audit)


def test_the_flow_cookie_is_cleared_at_the_callback(sso: Sso) -> None:
    reply = sso.sign_in()
    header = next(
        c for c in reply.headers.get_list('set-cookie') if c.startswith('__Host-op_flow=')
    )
    assert 'max-age=0' in header.lower() or '1970' in header


def test_the_same_person_signing_in_again_is_found_by_issuer_and_subject(sso: Sso) -> None:
    sso.sign_in(subject='alice')
    sso.sign_in(subject='alice', claims={'email': 'changed@example.test'})
    assert len(sso.world.users) == 1
    assert _signed_in_methods(sso) == ['oidc', 'oidc']
    assert sso.world.audit[-1]['detail']['created'] is False


def test_a_flow_is_used_once(sso: Sso) -> None:
    reply, browser = sso.begin()
    code, state = sso.provider.authorize(reply.headers['location'])
    assert sso.finish(code, state, browser).status_code == 303
    assert _error(sso.finish(code, state, browser)) == 'oidc_failed'
    assert len(sso.world.sessions) == 1


def test_an_unknown_state_is_refused(sso: Sso) -> None:
    reply, browser = sso.begin()
    code, _state = sso.provider.authorize(reply.headers['location'])
    refused = sso.finish(code, 'not-a-state', browser)
    assert _error(refused) == 'oidc_failed'
    assert not sso.world.sessions
    assert sso.world.audit[-1]['kind'] == 'sign_in_failed'


def test_a_callback_without_the_browsers_cookie_is_refused_and_the_flow_survives(sso: Sso) -> None:
    reply, browser = sso.begin()
    code, state = sso.provider.authorize(reply.headers['location'])
    assert _error(sso.finish(code, state, None)) == 'oidc_failed'
    assert not sso.world.sessions
    assert sso.finish(code, state, browser).status_code == 303
    assert len(sso.world.sessions) == 1


def test_an_attackers_code_planted_in_a_victims_browser_signs_nobody_in(sso: Sso) -> None:
    """The attacker starts a flow, signs in at the provider as themselves and gives the victim the callback
    link; the victim's browser holds the victim's own flow cookie or none."""
    attacker_start, attacker_browser = sso.begin()
    code, state = sso.provider.authorize(attacker_start.headers['location'], subject='attacker')
    _victim_start, victim_browser = sso.begin()
    assert _error(sso.finish(code, state, victim_browser)) == 'oidc_failed'
    assert _error(sso.finish(code, state, None)) == 'oidc_failed'
    assert not sso.world.sessions
    assert not sso.world.users
    assert sso.finish(code, state, attacker_browser).status_code == 303


def test_a_flow_with_no_stored_verifier_is_refused(sso: Sso) -> None:
    reply, browser = sso.begin()
    code, state = sso.provider.authorize(reply.headers['location'])
    sso.state.flows[0]['code_verifier'] = None
    assert _error(sso.finish(code, state, browser)) == 'oidc_failed'
    assert not sso.world.sessions


def test_an_expired_flow_is_refused(sso: Sso) -> None:
    reply, browser = sso.begin()
    code, state = sso.provider.authorize(reply.headers['location'])
    sso.state.flows[0]['expires_at'] = sso.state.flows[0]['created_at']
    assert _error(sso.finish(code, state, browser)) == 'oidc_failed'


def test_the_provider_reporting_an_error_is_refused(sso: Sso) -> None:
    reply, browser = sso.begin()
    _code, state = sso.provider.authorize(reply.headers['location'])
    refused = sso.client.get(
        CALLBACK,
        params={'error': 'access_denied', 'state': state},
        headers={'cookie': f'{oidc.FLOW_COOKIE}={browser}'},
        follow_redirects=False,
    )
    assert _error(refused) == 'oidc_failed'
    assert not sso.world.sessions


@pytest.mark.parametrize(
    'claims',
    [
        {'nonce': 'another-nonce'},
        {'iss': 'https://other-issuer.example.test'},
        {'aud': 'another-client'},
        {'exp': int(time.time()) - 3600},
        {'sub': None},
    ],
    ids=['nonce', 'issuer', 'audience', 'expired', 'no subject'],
)
def test_a_token_that_fails_a_check_signs_nobody_in(sso: Sso, claims: dict[str, Any]) -> None:
    refused = sso.sign_in(claims=claims)
    assert _error(refused) == 'oidc_failed'
    assert not sso.world.sessions
    assert not sso.world.users
    failed = sso.world.audit[-1]
    assert failed['kind'] == 'sign_in_failed'
    assert failed['outcome'] == 'refused'


def test_a_token_signed_with_the_wrong_key_signs_nobody_in(sso: Sso) -> None:
    refused = sso.sign_in(key=other_rsa_key())
    assert _error(refused) == 'oidc_failed'
    assert not sso.world.sessions


def test_no_token_or_secret_reaches_a_log_line_or_an_audit_row(
    sso: Sso, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level('DEBUG'):
        sso.sign_in(claims={'nonce': 'wrong'})
    rows = str(sso.world.audit)
    assert CLIENT_SECRET not in rows
    assert CLIENT_SECRET not in caplog.text
    assert 'eyJ' not in rows
    assert 'eyJ' not in caplog.text


# --- who a provider account is -------------------------------------------------------------


def test_a_pending_person_with_nothing_set_up_is_linked_by_a_verified_email(sso: Sso) -> None:
    waiting = sso.world.add_user(email='bea@example.test', state='pending', password_hash=None)
    reply = sso.sign_in(subject='bea-subject', claims={'email': 'Bea@Example.test'})
    assert reply.status_code == 303
    assert sso.state.extra.oidc[waiting.user_key] == (ISSUER, 'bea-subject')
    assert sso.world.users[waiting.user_key].state == 'active'
    assert len(sso.world.users) == 1
    assert sso.world.audit[-1]['detail'] == {'method': 'oidc', 'created': False, 'linked': True}


def test_a_link_by_an_email_the_provider_has_not_verified_is_refused(sso: Sso) -> None:
    waiting = sso.world.add_user(email='bea@example.test', state='pending', password_hash=None)
    for verified in (False, 'true', 1, None):
        refused = sso.sign_in(
            subject='bea-subject', claims={'email': 'bea@example.test', 'email_verified': verified}
        )
        assert _error(refused) == 'oidc_account_not_linked'
    assert waiting.user_key not in sso.state.extra.oidc
    assert not sso.world.sessions


@pytest.mark.parametrize(
    'change',
    [
        {'state': 'active'},
        {'state': 'pending', 'password_hash': 'x'},
        {'state': 'pending', 'is_owner': True, 'role': 'admin'},
        {'state': 'pending', 'role': 'admin'},
        {'state': 'disabled'},
    ],
    ids=['active', 'has a password', 'the owner', 'an administrator', 'disabled'],
)
def test_a_provider_account_never_attaches_to_an_account_that_has_credentials(
    sso: Sso, change: dict[str, Any]
) -> None:
    base: dict[str, Any] = {'email': 'cy@example.test', 'password_hash': None}
    held = sso.world.add_user(**{**base, **change})
    refused = sso.sign_in(subject='intruder', claims={'email': 'cy@example.test'})
    assert _error(refused) == 'oidc_account_not_linked'
    assert held.user_key not in sso.state.extra.oidc
    assert len(sso.world.users) == 1
    assert not sso.world.sessions


def test_a_pending_person_who_already_has_a_passkey_is_not_linked(sso: Sso) -> None:
    held = sso.world.add_user(email='di@example.test', state='pending', password_hash=None)
    sso.world.passkeys[held.user_key] = 1
    refused = sso.sign_in(subject='intruder', claims={'email': 'di@example.test'})
    assert _error(refused) == 'oidc_account_not_linked'


def test_a_new_account_is_never_made_with_an_email_an_account_holds(sso: Sso) -> None:
    sso.world.add_user(email='ed@example.test')
    refused = sso.sign_in(subject='intruder', claims={'email': 'ED@example.test'})
    assert _error(refused) == 'oidc_account_not_linked'
    assert len(sso.world.users) == 1


def test_auto_create_off_refuses_a_stranger_and_still_signs_in_a_linked_person(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    sso.sign_in(subject='fay')
    sso.world.sign_in_is(oidc_auto_create=False)
    assert _error(sso.sign_in(subject='stranger')) == 'oidc_account_not_linked'
    assert sso.sign_in(subject='fay').status_code == 303
    assert len(sso.world.users) == 1


def test_a_stranger_without_a_verified_email_gets_no_account(sso: Sso) -> None:
    refused = sso.sign_in(subject='gus', claims={'email_verified': False})
    assert _error(refused) == 'oidc_account_not_linked'
    refused = sso.sign_in(subject='gus', claims={'email': None})
    assert _error(refused) == 'oidc_account_not_linked'
    assert not sso.world.users


@pytest.mark.parametrize('state', ['disabled', 'pending', 'deleting', 'deleted'])
def test_a_linked_person_who_is_not_active_is_refused(sso: Sso, state: str) -> None:
    sso.sign_in(subject='hal')
    (person,) = sso.world.users.values()
    sso.world.users[person.user_key] = replace(person, state=state)
    refused = sso.sign_in(subject='hal')
    assert _error(refused) == 'user_not_active'
    assert len(sso.world.sessions) == 1


def test_a_provider_that_signs_the_same_subject_under_another_issuer_is_another_person(
    sso: Sso,
) -> None:
    sso.sign_in(subject='ivy')
    (person,) = sso.world.users.values()
    sso.state.extra.oidc[person.user_key] = ('https://other.example.test', 'ivy')
    assert _error(sso.sign_in(subject='ivy')) == 'oidc_account_not_linked'


def test_start_is_limited_per_address(sso: Sso) -> None:
    places = [sso.begin()[0].headers['location'] for _ in range(61)]
    assert all(place.startswith(ISSUER) for place in places[:60])
    assert places[60] == '/login?error=too_many_attempts'
    assert len(sso.state.flows) == 60


# --- the provider's role and quota claims ----------------------------------------------------


def _claims_on(sso: Sso, *, role: str | None = 'groups', quota: str | None = None) -> None:
    sso.world.sign_in_is(oidc_role_claim=role, oidc_quota_claim=quota)


def _only_person(sso: Sso) -> UserRecord:
    (person,) = sso.world.users.values()
    return person


ADMIN_GROUP = 'openprocessor-admin'


def test_the_role_claim_makes_a_person_in_the_admin_group_an_administrator(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    _claims_on(sso)
    assert sso.sign_in(subject='ann', claims={'groups': ['family', ADMIN_GROUP]}).status_code == 303
    assert _only_person(sso).role == 'admin'
    assert sso.world.kinds() == [
        'user_created',
        'user_changed',
        'oidc_claims_applied',
        'sign_in',
    ]
    applied = sso.world.audit[2]
    assert applied['detail'] == {'fields': ['role']}
    assert applied['subject_user_key'] == _only_person(sso).user_key


def test_the_role_claim_demotes_a_person_who_left_the_admin_group(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    _claims_on(sso)
    sso.sign_in(subject='ann', claims={'groups': [ADMIN_GROUP]})
    assert _only_person(sso).role == 'admin'
    sso.sign_in(subject='ann', claims={'groups': ['family']})
    assert _only_person(sso).role == 'user'
    sso.sign_in(subject='ann', claims={'groups': []})
    assert _only_person(sso).role == 'user'
    assert sso.world.kinds().count('oidc_claims_applied') == 2


def test_a_token_without_the_role_claim_falls_to_the_default_role(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dex omits ``groups`` for a person in none: with a role mapping configured that is the empty set,
    so a person removed from every provider group is demoted (fail closed)."""
    _claims_on(sso)
    sso.sign_in(subject='ann', claims={'groups': [ADMIN_GROUP]})
    sso.sign_in(subject='ann')
    assert _only_person(sso).role == 'user'
    assert sso.world.kinds().count('oidc_claims_applied') == 2


def test_a_new_person_without_the_role_claim_is_a_user_when_a_mapping_is_configured(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    _claims_on(sso)
    sso.sign_in(subject='ann')
    assert _only_person(sso).role == 'user'


def test_the_role_claim_absent_changes_nothing_without_a_mapping(sso: Sso) -> None:
    sso.sign_in(subject='ann')
    assert _only_person(sso).role == 'user'
    assert 'oidc_claims_applied' not in sso.world.kinds()


def test_an_oidc_sign_in_ends_the_session_it_was_made_with(sso: Sso) -> None:
    first = sso.sign_in(subject='ann')
    old = _cookie(first, SESSION_COOKIE)
    assert old
    reply, browser = sso.begin()
    code, state = sso.provider.authorize(reply.headers['location'], subject='ann')
    headers = {'cookie': f'{oidc.FLOW_COOKIE}={browser}; {SESSION_COOKIE}={old}'}
    second = sso.client.get(
        CALLBACK, params={'code': code, 'state': state}, headers=headers, follow_redirects=False
    )
    assert second.status_code == 303
    new = _cookie(second, SESSION_COOKIE)
    assert new
    assert new != old
    assert (
        sso.client.get(
            '/curation/auth/session', headers={'cookie': f'{SESSION_COOKIE}={old}'}
        ).status_code
        == 401
    )
    assert (
        sso.client.get(
            '/curation/auth/session', headers={'cookie': f'{SESSION_COOKIE}={new}'}
        ).status_code
        == 200
    )


def test_without_a_configured_role_claim_the_admin_group_promotes_nobody(sso: Sso) -> None:
    sso.sign_in(subject='ann', claims={'groups': [ADMIN_GROUP]})
    assert _only_person(sso).role == 'user'
    assert 'oidc_claims_applied' not in sso.world.kinds()


def test_the_claim_name_and_the_admin_group_are_settings(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    _claims_on(sso, role='roles')
    sso.world.sign_in_is(oidc_admin_group='photo-admins')
    sso.sign_in(subject='ann', claims={'groups': [ADMIN_GROUP], 'roles': ['photo-admins']})
    assert _only_person(sso).role == 'admin'


@pytest.mark.parametrize('value', [7, {'a': 1}, True])
def test_a_role_claim_that_is_not_a_list_of_groups_changes_nothing(
    sso: Sso, monkeypatch: pytest.MonkeyPatch, value: Any
) -> None:
    _claims_on(sso)
    sso.sign_in(subject='ann', claims={'groups': [ADMIN_GROUP]})
    sso.sign_in(subject='ann', claims={'groups': value})
    assert _only_person(sso).role == 'admin'


def test_the_role_claim_never_touches_the_owner(sso: Sso, monkeypatch: pytest.MonkeyPatch) -> None:
    _claims_on(sso)
    owner = sso.world.add_user(
        email='owner@example.test', is_owner=True, role='admin', password_hash=None
    )
    sso.state.extra.oidc[owner.user_key] = (ISSUER, 'owner-subject')
    assert sso.sign_in(subject='owner-subject', claims={'groups': ['family']}).status_code == 303
    kept = sso.world.users[owner.user_key]
    assert (kept.role, kept.is_owner, kept.state) == ('admin', True, 'active')
    assert 'oidc_claims_applied' not in sso.world.kinds()


def test_the_quota_claim_sets_the_limit_in_bytes_from_gibibytes(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    _claims_on(sso, role=None, quota='quota_gib')
    sso.sign_in(subject='ann', claims={'quota_gib': 5})
    key = _only_person(sso).user_key
    assert sso.state.extra.quotas[key] == 5 * 1024**3
    sso.sign_in(subject='ann', claims={'quota_gib': 0.5})
    assert sso.state.extra.quotas[key] == 1024**3 // 2
    assert sso.world.kinds().count('oidc_claims_applied') == 2
    assert sso.world.audit[-2]['detail'] == {'fields': ['quota_bytes']}


def test_a_quota_claim_that_has_not_changed_writes_nothing(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    _claims_on(sso, role=None, quota='quota_gib')
    sso.sign_in(subject='ann', claims={'quota_gib': 5})
    before = list(sso.world.kinds())
    sso.sign_in(subject='ann', claims={'quota_gib': 5})
    assert sso.world.kinds()[len(before) :] == ['sign_in']


@pytest.mark.parametrize('value', [-1, 'ten', True, None, [5], 1e30, float(2**70)])
def test_a_quota_claim_that_is_not_a_sensible_size_changes_nothing(
    sso: Sso, monkeypatch: pytest.MonkeyPatch, value: Any
) -> None:
    _claims_on(sso, role=None, quota='quota_gib')
    sso.sign_in(subject='ann', claims={'quota_gib': 5})
    key = _only_person(sso).user_key
    assert sso.sign_in(subject='ann', claims={'quota_gib': value}).status_code == 303
    assert sso.state.extra.quotas[key] == 5 * 1024**3


def test_a_token_without_the_quota_claim_leaves_the_limit_alone(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    _claims_on(sso, role=None, quota='quota_gib')
    sso.sign_in(subject='ann', claims={'quota_gib': 5})
    sso.sign_in(subject='ann')
    assert sso.state.extra.quotas[_only_person(sso).user_key] == 5 * 1024**3


def test_a_refused_sign_in_applies_no_claims(sso: Sso, monkeypatch: pytest.MonkeyPatch) -> None:
    _claims_on(sso, quota='quota_gib')
    sso.sign_in(subject='ann')
    key = _only_person(sso).user_key
    sso.world.users[key] = replace(sso.world.users[key], state='disabled')
    refused = sso.sign_in(subject='ann', claims={'groups': [ADMIN_GROUP], 'quota_gib': 9})
    assert _error(refused) == 'user_not_active'
    assert sso.world.users[key].role == 'user'
    assert sso.state.extra.quotas.get(key) is None


def test_a_role_claim_that_is_one_string_counts_as_a_list_of_one(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    _claims_on(sso)
    sso.sign_in(subject='ann', claims={'groups': ADMIN_GROUP})
    assert _only_person(sso).role == 'admin'


# --- step-up and sign-out ---------------------------------------------------------------------

REAUTH = '/curation/auth/oidc/reauth'
LOGOUT = '/curation/auth/logout'


def _session_cookie(reply: Response) -> dict[str, str]:
    token = _cookie(reply, SESSION_COOKIE)
    assert token
    return {'cookie': f'{SESSION_COOKIE}={token}'}


def _reauth_round_trip(
    sso: Sso,
    headers: dict[str, str],
    *,
    subject: str = 'ann',
    claims: dict[str, Any] | None = None,
) -> Response:
    started = sso.client.get(
        REAUTH, params={'return_to': '/account'}, headers=headers, follow_redirects=False
    )
    assert started.status_code == 303
    browser = _cookie(started, oidc.FLOW_COOKIE)
    code, state = sso.provider.authorize(
        started.headers['location'], subject=subject, claims=claims
    )
    return sso.finish(code, state, browser)


def test_a_confirmation_asks_the_provider_to_sign_the_person_in_again(sso: Sso) -> None:
    headers = _session_cookie(sso.sign_in(subject='ann'))
    started = sso.client.get(REAUTH, headers=headers, follow_redirects=False)
    assert started.status_code == 303
    query = {k: v[0] for k, v in parse_qs(urlsplit(started.headers['location']).query).items()}
    assert (query['prompt'], query['max_age']) == ('login', '0')
    flow = sso.state.flows[-1]
    person = next(iter(sso.world.users.values()))
    assert (flow['kind'], flow['user_key']) == ('oidc_reauth', person.user_key)
    assert flow['session_key'] == 1
    assert _cookie(started, oidc.FLOW_COOKIE)


def test_a_confirmation_needs_a_signed_in_person(sso: Sso) -> None:
    reply = sso.client.get(REAUTH, follow_redirects=False)
    assert reply.status_code == 401
    assert sso.state.flows == []


def test_a_person_with_no_provider_account_cannot_confirm_this_way(sso: Sso) -> None:
    sso.world.add_user(email='pw@example.test')
    login = sso.client.post(
        '/curation/auth/login',
        json={'email': 'pw@example.test', 'password': PASSWORD},
        headers={'origin': 'http://localhost:5184'},
    )
    token = _cookie(login, SESSION_COOKIE)
    assert login.status_code == 200
    reply = sso.client.get(
        REAUTH, headers={'cookie': f'{SESSION_COOKIE}={token}'}, follow_redirects=False
    )
    assert _error(reply) == 'oidc_account_not_linked'


def test_a_confirmation_gives_a_new_session_with_a_fresh_step_up(sso: Sso) -> None:
    first = sso.sign_in(subject='ann')
    headers = _session_cookie(first)
    old_token = _cookie(first, SESSION_COOKIE)
    done = _reauth_round_trip(sso, headers)
    assert done.status_code == 303
    assert done.headers['location'] == '/account'
    new_token = _cookie(done, SESSION_COOKIE)
    assert new_token
    assert new_token != old_token
    assert sso.world.sessions[1]['revoked_at'] is not None
    assert sso.world.sessions[2]['revoked_at'] is None
    assert sso.world.sessions[2]['auth_method'] == 'oidc'
    assert sso.state.session_issuers[2] == ISSUER
    assert sso.world.audit[-1]['kind'] == 'reauth'
    assert sso.world.audit[-1]['outcome'] == 'ok'
    assert sso.world.audit[-1]['detail'] == {'method': 'oidc'}


def test_another_providers_person_cannot_confirm_someone_elses_session(sso: Sso) -> None:
    headers = _session_cookie(sso.sign_in(subject='ann'))
    sso.sign_in(subject='bob')
    done = _reauth_round_trip(sso, headers, subject='bob')
    assert _error(done) == 'oidc_failed'
    assert sso.world.sessions[1]['revoked_at'] is None
    assert sso.world.audit[-1]['kind'] == 'reauth'
    assert sso.world.audit[-1]['outcome'] == 'refused'


@pytest.mark.parametrize(
    'auth_time', ['an_hour_ago', None, 'now', True], ids=['an_hour_ago', 'none', 'text', 'bool']
)
def test_a_confirmation_needs_a_recent_authentication_time(sso: Sso, auth_time: Any) -> None:
    # The time is read here, not at collection: every xdist worker must collect the same ids.
    if auth_time == 'an_hour_ago':
        auth_time = int(time.time()) - 3600
    headers = _session_cookie(sso.sign_in(subject='ann'))
    done = _reauth_round_trip(sso, headers, claims={'auth_time': auth_time})
    assert _error(done) == 'oidc_failed'
    assert sso.world.sessions[1]['revoked_at'] is None
    assert len(sso.world.sessions) == 1


def test_a_confirmation_of_a_session_that_ended_meanwhile_is_refused(sso: Sso) -> None:
    headers = _session_cookie(sso.sign_in(subject='ann'))
    started = sso.client.get(REAUTH, headers=headers, follow_redirects=False)
    browser = _cookie(started, oidc.FLOW_COOKIE)
    code, state = sso.provider.authorize(started.headers['location'], subject='ann')
    sso.world.sessions[1]['revoked_at'] = sso.world.sessions[1]['created_at']
    done = sso.finish(code, state, browser)
    assert done.status_code == 401
    assert len(sso.world.sessions) == 1


def test_signing_out_of_a_provider_session_names_the_providers_end_session_address(
    sso: Sso,
) -> None:
    headers = {**_session_cookie(sso.sign_in(subject='ann')), 'origin': 'http://localhost:5184'}
    out = sso.client.post(LOGOUT, headers=headers)
    assert out.status_code == 200
    url = out.json()['end_session_url']
    parts = urlsplit(url)
    assert f'{parts.scheme}://{parts.netloc}{parts.path}' == f'{ISSUER}/logout'
    assert {k: v[0] for k, v in parse_qs(parts.query).items()} == {
        'client_id': CLIENT_ID,
        'post_logout_redirect_uri': 'https://photos.example.test:5184/login',
    }
    assert sso.world.sessions[1]['revoked_at'] is not None


def test_signing_out_of_a_password_session_names_no_provider_address(sso: Sso) -> None:
    sso.world.add_user(email='pw@example.test')
    login = sso.client.post(
        '/curation/auth/login',
        json={'email': 'pw@example.test', 'password': PASSWORD},
        headers={'origin': 'http://localhost:5184'},
    )
    token = _cookie(login, SESSION_COOKIE)
    out = sso.client.post(
        LOGOUT,
        headers={'cookie': f'{SESSION_COOKIE}={token}', 'origin': 'http://localhost:5184'},
    )
    assert out.status_code == 200
    assert out.json()['end_session_url'] is None


def test_a_provider_with_no_end_session_endpoint_still_signs_the_person_out(sso: Sso) -> None:
    sso.provider.document_changes['end_session_endpoint'] = None
    headers = {**_session_cookie(sso.sign_in(subject='ann')), 'origin': 'http://localhost:5184'}
    out = sso.client.post(LOGOUT, headers=headers)
    assert out.status_code == 200
    assert out.json()['end_session_url'] is None
    assert sso.world.sessions[1]['revoked_at'] is not None


def test_a_provider_that_is_down_at_sign_out_still_signs_the_person_out(
    sso: Sso, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = {**_session_cookie(sso.sign_in(subject='ann')), 'origin': 'http://localhost:5184'}
    oidc_provider.clear_cache()

    def down(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('down')

    monkeypatch.setattr(
        oidc_provider, '_http_options', lambda: {'transport': httpx2.MockTransport(down)}
    )
    out = sso.client.post(LOGOUT, headers=headers)
    assert out.status_code == 200
    assert out.json()['end_session_url'] is None
    assert sso.world.sessions[1]['revoked_at'] is not None


# --- the provider follows the server settings -------------------------------------------------


def _discovery_fetches(sso: Sso) -> int:
    return sum('openid-configuration' in request for request in sso.provider.requests)


def test_a_provider_document_is_kept_only_while_the_settings_are_the_ones_it_was_read_under(
    sso: Sso,
) -> None:
    sso.begin()
    sso.begin()
    assert _discovery_fetches(sso) == 1
    sso.world.sign_in_is(oidc_allow_http=True)
    sso.begin()
    assert _discovery_fetches(sso) == 2


def test_a_changed_client_id_reaches_the_next_sign_in(sso: Sso) -> None:
    first, _ = sso.begin()
    assert f'client_id={CLIENT_ID}' in first.headers['location']
    sso.world.sign_in_is(oidc_client_id='another-client')
    second, _ = sso.begin()
    assert 'client_id=another-client' in second.headers['location']


def test_an_unreadable_settings_document_refuses_the_provider_sign_in(sso: Sso) -> None:
    sso.world.settings_unreadable = True
    reply, _ = sso.begin()
    assert reply.status_code == 503
    assert reply.json()['detail']['error'] == 'server_settings_unreadable'
    assert sso.state.flows == []

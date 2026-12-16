"""The provider side of single sign-on: discovery, the key set, the code exchange and the ID token check.

Offline: a fake provider with its own key pair answers through ``httpx2.MockTransport``, and tokens are
signed locally with joserfc (``_oidc_provider``). Pages: Authlib's httpx client, joserfc's JWT guide and
OpenID Connect Core 1.0 section 3.1.3.7, named in ``src/services/accounts/oidc_provider.py``.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import replace
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from _oidc_provider import (
    CLIENT_ID,
    CLIENT_SECRET,
    ISSUER,
    NEW_KEY,
    REDIRECT_URI,
    FakeProvider,
    other_rsa_key,
    s256,
)
from joserfc.jwk import OctKey

from src.services.accounts import oidc_provider
from src.services.accounts.oidc_provider import ProviderConfig, ProviderError


VERIFIER = 'v' * 64
NONCE = 'nonce-1'
STATE = 'state-1'


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    fake = FakeProvider()
    monkeypatch.setattr(
        oidc_provider,
        '_http_options',
        lambda: {'transport': httpx2.MockTransport(fake.handler)},
    )
    oidc_provider.clear_cache()
    return fake


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    ticking = Clock()
    monkeypatch.setattr(oidc_provider, '_clock', ticking)
    return ticking


CONFIG = ProviderConfig(
    issuer=ISSUER,
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    scopes=('openid', 'email', 'profile'),
    settings_revision=1,
)


AN_HOUR_AGO = 'an hour ago'
IN_AN_HOUR = 'in an hour'


async def _grant(
    provider: FakeProvider, claims: dict[str, Any] | None = None, **kwargs: Any
) -> str:
    """Start a flow and let the person sign in at the provider: the code to exchange."""
    url = await oidc_provider.authorization_url(
        CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
    )
    code, _state = provider.authorize(url, claims=claims, **kwargs)
    return code


async def _exchange(
    code: str, *, nonce: str = NONCE, config: ProviderConfig = CONFIG
) -> dict[str, Any]:
    return await oidc_provider.exchange(
        config,
        redirect_uri=REDIRECT_URI,
        code=code,
        code_verifier=VERIFIER,
        nonce=nonce,
        now=int(time.time()),
    )


@pytest.mark.asyncio
async def test_the_authorization_url_carries_pkce_s256_nonce_state_and_the_scopes(
    provider: FakeProvider,
) -> None:
    url = await oidc_provider.authorization_url(
        CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
    )
    parts = urlsplit(url)
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    assert f'{parts.scheme}://{parts.netloc}{parts.path}' == f'{ISSUER}/authorize'
    assert query['code_challenge'] == s256(VERIFIER)
    assert query['code_challenge_method'] == 'S256'
    assert (query['state'], query['nonce'], query['client_id']) == (STATE, NONCE, CLIENT_ID)
    assert query['redirect_uri'] == REDIRECT_URI
    assert query['scope'] == 'openid email profile'
    assert query['response_type'] == 'code'
    assert 'prompt' not in query
    assert VERIFIER not in url


@pytest.mark.asyncio
async def test_a_confirmation_asks_the_provider_to_sign_the_person_in_again(
    provider: FakeProvider,
) -> None:
    url = await oidc_provider.authorization_url(
        CONFIG,
        redirect_uri=REDIRECT_URI,
        state=STATE,
        nonce=NONCE,
        code_verifier=VERIFIER,
        confirm=True,
    )
    query = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
    assert (query['prompt'], query['max_age']) == ('login', '0')


@pytest.mark.asyncio
async def test_a_round_trip_sends_the_verifier_and_the_secret_and_answers_the_claims(
    provider: FakeProvider,
) -> None:
    claims = await _exchange(await _grant(provider, subject='abc'))
    assert (claims['sub'], claims['iss'], claims['aud']) == ('abc', ISSUER, CLIENT_ID)
    assert provider.last_token_form['code_verifier'] == VERIFIER
    assert provider.last_token_form['redirect_uri'] == REDIRECT_URI
    expected = base64.b64encode(f'{CLIENT_ID}:{CLIENT_SECRET}'.encode()).decode()
    assert provider.last_token_authorization == f'Basic {expected}'


@pytest.mark.asyncio
async def test_an_es256_token_is_accepted(provider: FakeProvider) -> None:
    ec = provider.keys[1]
    claims = await _exchange(await _grant(provider, key=ec, alg='ES256'))
    assert claims['sub'] == 'subject-1'


@pytest.mark.asyncio
async def test_a_client_that_the_provider_only_takes_in_the_body_sends_it_there(
    provider: FakeProvider,
) -> None:
    provider.document_changes['token_endpoint_auth_methods_supported'] = ['client_secret_post']
    await _exchange(await _grant(provider))
    assert provider.last_token_authorization == ''
    assert provider.last_token_form['client_secret'] == CLIENT_SECRET


@pytest.mark.asyncio
async def test_the_document_and_the_keys_are_fetched_once_for_an_hour(
    provider: FakeProvider, clock: Clock
) -> None:
    await _exchange(await _grant(provider))
    await _exchange(await _grant(provider))
    assert provider.requests.count('/.well-known/openid-configuration') == 1
    assert provider.requests.count('/keys') == 1
    clock.now += oidc_provider.METADATA_TTL + 1
    await _exchange(await _grant(provider))
    assert provider.requests.count('/.well-known/openid-configuration') == 2
    assert provider.requests.count('/keys') == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'claims',
    [
        {'iss': 'https://other.example.test'},
        {'aud': 'someone-else'},
        {'aud': ['someone-else', 'another']},
        {'exp': AN_HOUR_AGO},
        {'iat': IN_AN_HOUR},
        {'nonce': 'not-the-nonce'},
        {'nonce': None},
        {'sub': None},
        {'exp': None},
        {'iat': None},
        {'iss': None},
        {'aud': None},
        {'aud': [CLIENT_ID, 'another']},
        {'aud': [CLIENT_ID, 'another'], 'azp': 'another'},
        {'azp': 'another'},
        {'sub': 's' * 256},
    ],
    ids=lambda c: ','.join(f'{k}={v!r}'[:30] for k, v in c.items()),
)
async def test_a_token_that_breaks_a_claim_rule_is_refused(
    provider: FakeProvider, claims: dict[str, Any]
) -> None:
    # The clock is read here, not at collection: every xdist worker must collect the same ids.
    offsets = {AN_HOUR_AGO: -3600, IN_AN_HOUR: 3600}
    now = int(time.time())
    claims = {
        k: now + offsets[v] if isinstance(v, str) and v in offsets else v for k, v in claims.items()
    }
    with pytest.raises(ProviderError):
        await _exchange(await _grant(provider, claims))


@pytest.mark.asyncio
async def test_several_audiences_with_the_client_as_azp_hold(provider: FakeProvider) -> None:
    claims = await _exchange(
        await _grant(provider, {'aud': [CLIENT_ID, 'another'], 'azp': CLIENT_ID})
    )
    assert claims['azp'] == CLIENT_ID


@pytest.mark.asyncio
async def test_a_token_with_a_small_clock_difference_holds_within_the_leeway(
    provider: FakeProvider,
) -> None:
    soon = int(time.time()) + 30
    assert (await _exchange(await _grant(provider, {'iat': soon})))['iat'] == soon


@pytest.mark.asyncio
async def test_a_token_signed_with_another_key_of_the_same_id_is_refused(
    provider: FakeProvider,
) -> None:
    with pytest.raises(ProviderError):
        await _exchange(await _grant(provider, key=other_rsa_key()))


@pytest.mark.asyncio
async def test_an_unsigned_token_is_refused(provider: FakeProvider) -> None:
    def unsigned(_claims: dict[str, Any], **_kw: Any) -> str:
        def part(value: dict[str, Any]) -> str:
            return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b'=').decode()

        now = int(time.time())
        claims = {
            'iss': ISSUER,
            'sub': 's',
            'aud': CLIENT_ID,
            'iat': now,
            'exp': now + 99,
            'nonce': NONCE,
        }
        return f'{part({"alg": "none", "kid": "test-key-1"})}.{part(claims)}.'

    provider.mint = unsigned
    with pytest.raises(ProviderError):
        await _exchange(await _grant(provider))


@pytest.mark.asyncio
async def test_a_token_signed_with_a_shared_secret_is_refused(provider: FakeProvider) -> None:
    secret = OctKey.import_key('a-shared-secret-of-at-least-thirty-two-bytes')
    with pytest.raises(ProviderError):
        await _exchange(await _grant(provider, key=secret, alg='HS256'))


@pytest.mark.asyncio
async def test_a_new_key_id_refetches_the_key_set_once_and_then_holds(
    provider: FakeProvider, clock: Clock
) -> None:
    await _exchange(await _grant(provider))
    clock.now += oidc_provider.KEYS_REFETCH_COOLDOWN + 1
    provider.keys = [NEW_KEY]
    claims = await _exchange(await _grant(provider, key=NEW_KEY))
    assert claims['sub'] == 'subject-1'
    assert provider.requests.count('/keys') == 2


@pytest.mark.asyncio
async def test_an_unknown_key_id_is_not_refetched_twice_within_a_minute(
    provider: FakeProvider, clock: Clock
) -> None:
    await _exchange(await _grant(provider))
    clock.now += 5
    provider.keys = [NEW_KEY]
    with pytest.raises(ProviderError):
        await _exchange(await _grant(provider, key=NEW_KEY))
    assert provider.requests.count('/keys') == 1


@pytest.mark.asyncio
async def test_a_document_that_names_another_issuer_is_refused(provider: FakeProvider) -> None:
    provider.document_changes['issuer'] = 'https://evil.example.test'
    with pytest.raises(ProviderError):
        await oidc_provider.authorization_url(
            CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('name', ['authorization_endpoint', 'token_endpoint', 'jwks_uri'])
async def test_an_endpoint_that_is_plain_http_is_refused(provider: FakeProvider, name: str) -> None:
    provider.document_changes[name] = 'http://idp.example.test/x'
    with pytest.raises(ProviderError):
        await oidc_provider.authorization_url(
            CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
        )


@pytest.mark.asyncio
async def test_a_provider_without_pkce_s256_is_refused(provider: FakeProvider) -> None:
    provider.document_changes['code_challenge_methods_supported'] = ['plain']
    with pytest.raises(ProviderError):
        await oidc_provider.authorization_url(
            CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
        )


@pytest.mark.parametrize(
    ('url', 'allow_http', 'allowed'),
    [
        ('https://idp.example.test/a', False, True),
        ('http://idp.example.test/a', False, False),
        ('http://idp.example.test/a', True, True),
        ('http://localhost:5556/a', False, True),
        ('http://127.0.0.1:5556/a', False, True),
        ('ftp://idp.example.test/a', True, False),
        ('https://user:pw@idp.example.test/a', False, False),
        ('https:///a', False, False),
    ],
)
def test_which_provider_addresses_may_be_used(url: str, allow_http: bool, allowed: bool) -> None:
    assert oidc_provider.transport_allowed(url, allow_http=allow_http) is allowed


@pytest.mark.asyncio
async def test_a_token_answer_without_an_id_token_is_refused(provider: FakeProvider) -> None:
    provider.drop_id_token = True
    with pytest.raises(ProviderError):
        await _exchange(await _grant(provider))


@pytest.mark.asyncio
async def test_an_error_from_the_token_endpoint_is_a_provider_error(provider: FakeProvider) -> None:
    code = await _grant(provider)
    provider.token_status = 400
    with pytest.raises(ProviderError):
        await _exchange(code)


@pytest.mark.asyncio
async def test_a_code_with_another_verifier_is_refused_by_the_provider(
    provider: FakeProvider,
) -> None:
    code = await _grant(provider)
    with pytest.raises(ProviderError):
        await oidc_provider.exchange(
            CONFIG,
            redirect_uri=REDIRECT_URI,
            code=code,
            code_verifier='x' * 64,
            nonce=NONCE,
            now=int(time.time()),
        )


@pytest.mark.asyncio
async def test_a_provider_that_cannot_be_reached_is_a_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('down')

    monkeypatch.setattr(
        oidc_provider, '_http_options', lambda: {'transport': httpx2.MockTransport(refuse)}
    )
    oidc_provider.clear_cache()
    with pytest.raises(ProviderError):
        await oidc_provider.authorization_url(
            CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
        )


@pytest.mark.asyncio
async def test_a_document_over_a_mebibyte_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    big = httpx2.Response(
        200, content=b'{"a": "' + b'x' * (oidc_provider.MAX_BODY_BYTES + 1) + b'"}'
    )
    monkeypatch.setattr(
        oidc_provider, '_http_options', lambda: {'transport': httpx2.MockTransport(lambda _r: big)}
    )
    oidc_provider.clear_cache()
    with pytest.raises(ProviderError):
        await oidc_provider.authorization_url(
            CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
        )


@pytest.mark.asyncio
async def test_the_end_session_address_names_the_client_and_never_a_token_hint(
    provider: FakeProvider,
) -> None:
    url = await oidc_provider.end_session_url(
        CONFIG, post_logout_redirect_uri='https://photos.example.test:5184/login'
    )
    assert url is not None
    parts = urlsplit(url)
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    assert f'{parts.scheme}://{parts.netloc}{parts.path}' == f'{ISSUER}/logout'
    assert query == {
        'client_id': CLIENT_ID,
        'post_logout_redirect_uri': 'https://photos.example.test:5184/login',
    }


@pytest.mark.asyncio
async def test_a_provider_with_no_end_session_endpoint_has_none(provider: FakeProvider) -> None:
    provider.document_changes['end_session_endpoint'] = None
    assert await oidc_provider.end_session_url(CONFIG, post_logout_redirect_uri='/login') is None


@pytest.mark.asyncio
async def test_a_new_settings_revision_never_reads_the_document_of_the_old_one(
    provider: FakeProvider, clock: Clock
) -> None:
    del clock
    await oidc_provider.authorization_url(
        CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
    )
    await oidc_provider.authorization_url(
        CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
    )
    assert provider.requests.count('/.well-known/openid-configuration') == 1
    await oidc_provider.authorization_url(
        replace(CONFIG, settings_revision=2),
        redirect_uri=REDIRECT_URI,
        state=STATE,
        nonce=NONCE,
        code_verifier=VERIFIER,
    )
    assert provider.requests.count('/.well-known/openid-configuration') == 2


@pytest.mark.asyncio
async def test_verifying_the_discovery_document_fetches_it_fresh_each_time_and_keeps_nothing(
    provider: FakeProvider,
) -> None:
    await oidc_provider.verify_discovery(CONFIG)
    await oidc_provider.verify_discovery(CONFIG)
    assert provider.requests.count('/.well-known/openid-configuration') == 2
    await oidc_provider.authorization_url(
        CONFIG, redirect_uri=REDIRECT_URI, state=STATE, nonce=NONCE, code_verifier=VERIFIER
    )
    assert provider.requests.count('/.well-known/openid-configuration') == 3


@pytest.mark.asyncio
async def test_a_provider_that_does_not_answer_its_document_fails_the_verification(
    provider: FakeProvider,
) -> None:
    provider.document_changes = {'issuer': 'https://another.example.test'}
    with pytest.raises(ProviderError):
        await oidc_provider.verify_discovery(CONFIG)
    provider.document_changes = {'token_endpoint': None}
    with pytest.raises(ProviderError):
        await oidc_provider.verify_discovery(CONFIG)


@pytest.mark.asyncio
async def test_a_plain_http_issuer_fails_the_verification_unless_the_setting_allows_it(
    provider: FakeProvider,
) -> None:
    plain = replace(CONFIG, issuer='http://idp.example.test')
    with pytest.raises(ProviderError, match='not https'):
        await oidc_provider.verify_discovery(plain)
    assert provider.requests == []

"""The test provider of the oidc_claims row (docker/test/fake_oidc.py): the app's own checks accept its honest tokens
and refuse the forged ones, over a real HTTP round trip on loopback (no stack)."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import pytest
from joserfc import jwt
from joserfc.errors import JoseError
from joserfc.jwk import KeySet

from src.services.accounts import oidc, oidc_provider


REPO = Path(__file__).resolve().parents[2]
CLIENT = 'op-gate'
SECRET = 'a-test-secret'  # the throwaway client secret of this test's provider
REDIRECT = 'https://app.test/curation/auth/oidc/callback'


@pytest.fixture
def provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The module, started on a free loopback port with its issuer at that address."""
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    secret_file = tmp_path / 'secret'
    secret_file.write_text(SECRET)
    monkeypatch.setenv('FAKE_OIDC_ISSUER', f'http://127.0.0.1:{port}/idp')
    monkeypatch.setenv('FAKE_OIDC_PORT', str(port))
    monkeypatch.setenv('FAKE_OIDC_CLIENT_ID', CLIENT)
    monkeypatch.setenv('FAKE_OIDC_CLIENT_SECRET_FILE', str(secret_file))
    spec = importlib.util.spec_from_file_location(
        'fake_oidc_under_test', REPO / 'docker/test/fake_oidc.py'
    )
    assert spec is not None
    assert spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    server = ThreadingHTTPServer(('127.0.0.1', port), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield module
    server.shutdown()
    server.server_close()
    thread.join(5)
    del sys.modules[spec.name]


def sign_in(module: Any, **fake: str) -> dict[str, Any]:
    """One code flow against the provider: the claims of the ID token it issued (not verified)."""
    verifier = 'v' * 64
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=').decode()
    )
    query = {
        'client_id': CLIENT, 'redirect_uri': REDIRECT, 'state': 's1', 'nonce': 'n1', 'response_type': 'code',
        'code_challenge': challenge, 'code_challenge_method': 'S256',
        'fake_email': 'new@example.test', 'fake_sub': 'sub-1', **fake,
    }  # fmt: skip
    http = httpx.Client(follow_redirects=False, timeout=10)
    asked = http.get(f'{module.ISSUER}/authorize?{urlencode(query)}')
    assert asked.status_code == 302, asked.text
    back = parse_qs(urlparse(asked.headers['location']).query)
    assert back['state'] == ['s1']
    token = http.post(
        f'{module.ISSUER}/token',
        data={'grant_type': 'authorization_code', 'code': back['code'][0], 'redirect_uri': REDIRECT, 'code_verifier': verifier},
        auth=(CLIENT, SECRET),
    )  # fmt: skip
    assert token.status_code == 200, token.text
    keys = KeySet.import_key_set(http.get(f'{module.ISSUER}/jwks').json())
    return dict(jwt.decode(token.json()['id_token'], keys, algorithms=['RS256']).claims)


def verify(module: Any, claims: dict[str, Any]) -> None:
    oidc_provider.check_claims(
        claims, issuer=module.ISSUER, client_id=CLIENT, nonce='n1', now=int(time.time())
    )


def test_an_honest_token_passes_the_apps_checks_and_carries_the_quota_claim(provider: Any) -> None:
    claims = sign_in(provider, fake_claims=json.dumps({'quota_gib': 3, 'groups': ['staff']}))
    verify(provider, claims)
    settings: Any = SimpleNamespace(oidc_quota_claim='quota_gib')
    assert (
        oidc._claimed_quota(settings, claims) == 3 * 1024**3
    )  # the app's own reading of the claim


@pytest.mark.parametrize(
    ('fake', 'why'),
    [
        ({'fake_iss': 'https://elsewhere.example/idp'}, r'iss'),
        ({'fake_aud': json.dumps('another-client')}, r'aud'),
        ({'fake_aud': json.dumps([CLIENT, 'another-client'])}, r'several audiences and no azp'),
        ({'fake_azp': 'another-client'}, r'azp is another client'),
        ({'fake_exp': '-600'}, r'exp'),
    ],
)
def test_a_forged_token_is_refused_by_the_apps_checks(
    provider: Any, fake: dict[str, str], why: str
) -> None:
    claims = sign_in(provider, **fake)
    with pytest.raises((JoseError, oidc_provider.ProviderError), match=why):
        verify(provider, claims)


def test_a_code_is_used_once_and_a_wrong_verifier_or_secret_gets_nothing(provider: Any) -> None:
    challenge = base64.urlsafe_b64encode(hashlib.sha256(b'right').digest()).rstrip(b'=').decode()
    query = {
        'client_id': CLIENT, 'redirect_uri': REDIRECT, 'state': 's', 'nonce': 'n', 'code_challenge': challenge,
        'fake_email': 'x@example.test', 'fake_sub': 'x',
    }  # fmt: skip
    http = httpx.Client(follow_redirects=False)
    code = parse_qs(
        urlparse(
            http.get(f'{provider.ISSUER}/authorize?{urlencode(query)}').headers['location']
        ).query
    )['code'][0]
    form = {'grant_type': 'authorization_code', 'code': code, 'redirect_uri': REDIRECT}
    assert (
        http.post(
            f'{provider.ISSUER}/token',
            data={**form, 'code_verifier': 'wrong'},
            auth=(CLIENT, SECRET),
        ).status_code
        == 400
    )
    again = http.get(f'{provider.ISSUER}/authorize?{urlencode(query)}').headers['location']
    code = parse_qs(urlparse(again).query)['code'][0]
    form['code'] = code
    assert (
        http.post(
            f'{provider.ISSUER}/token',
            data={**form, 'code_verifier': 'right'},
            auth=(CLIENT, 'bad'),
        ).status_code
        == 401
    )
    assert (
        http.post(
            f'{provider.ISSUER}/token',
            data={**form, 'code_verifier': 'right'},
            auth=(CLIENT, SECRET),
        ).status_code
        == 200
    )
    assert (
        http.post(
            f'{provider.ISSUER}/token',
            data={**form, 'code_verifier': 'right'},
            auth=(CLIENT, SECRET),
        ).status_code
        == 400
    )


def test_an_authorization_without_the_person_is_refused(provider: Any) -> None:
    reply = httpx.get(
        f'{provider.ISSUER}/authorize?client_id={CLIENT}&redirect_uri={REDIRECT}',
        follow_redirects=False,
    )
    assert reply.status_code == 400


def test_the_discovery_document_names_the_issuer_it_is_served_for(provider: Any) -> None:
    document = httpx.get(f'{provider.ISSUER}/.well-known/openid-configuration').json()
    assert document['issuer'] == provider.ISSUER
    assert document['jwks_uri'].startswith(provider.ISSUER)

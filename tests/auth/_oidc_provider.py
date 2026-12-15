"""A fake OpenID Connect provider for the offline single sign-on tests.

It has its own RSA key pair (made by joserfc), serves a discovery document and a key set, and answers the
token endpoint, all through ``httpx2.MockTransport`` (no socket). Tokens are signed locally with joserfc
against that key set: foreign issuers, foreign audiences, expired tokens and wrong signatures are made by
changing one claim or signing with another key. Nothing here reaches a network.
"""

from __future__ import annotations

import base64
import hashlib
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
from joserfc import jwt
from joserfc.jwk import ECKey, KeySet, RSAKey


ISSUER = 'https://idp.example.test'
CLIENT_ID = 'op-client'
CLIENT_SECRET = 'a-client-secret-for-tests'
REDIRECT_URI = 'https://photos.example.test:5184/curation/auth/oidc/callback'
KID = 'test-key-1'

_RSA = RSAKey.generate_key(2048, parameters={'kid': KID, 'use': 'sig', 'alg': 'RS256'})
_OTHER_RSA = RSAKey.generate_key(2048, parameters={'kid': KID, 'use': 'sig', 'alg': 'RS256'})
_EC = ECKey.generate_key('P-256', parameters={'kid': 'test-ec', 'use': 'sig', 'alg': 'ES256'})
NEW_KEY = RSAKey.generate_key(2048, parameters={'kid': 'test-key-2', 'use': 'sig', 'alg': 'RS256'})


def s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode('ascii')).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b'=').decode('ascii')


@dataclass
class Granted:
    """What the provider remembers about an authorization it answered."""

    nonce: str
    challenge: str
    redirect_uri: str
    claims: dict[str, Any]
    key: Any
    alg: str


@dataclass
class FakeProvider:
    """The provider and what it was asked."""

    keys: list[RSAKey | ECKey] = field(default_factory=lambda: [_RSA, _EC])
    document_changes: dict[str, Any] = field(default_factory=dict)
    requests: list[str] = field(default_factory=list)
    granted: dict[str, Granted] = field(default_factory=dict)
    token_status: int = 200
    drop_id_token: bool = False
    seen_authorization: dict[str, str] = field(default_factory=dict)
    last_token_form: dict[str, str] = field(default_factory=dict)
    last_token_authorization: str = ''

    def document(self) -> dict[str, Any]:
        document = {
            'issuer': ISSUER,
            'authorization_endpoint': f'{ISSUER}/authorize',
            'token_endpoint': f'{ISSUER}/token',
            'jwks_uri': f'{ISSUER}/keys',
            'end_session_endpoint': f'{ISSUER}/logout',
            'code_challenge_methods_supported': ['S256'],
            'token_endpoint_auth_methods_supported': ['client_secret_basic'],
            'id_token_signing_alg_values_supported': ['RS256', 'ES256'],
        }
        document.update(self.document_changes)
        return {k: v for k, v in document.items() if v is not None}

    def key_set(self) -> Mapping[str, object]:
        return KeySet(list(self.keys)).as_dict(private=False)

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        self.requests.append(path)
        if path == '/.well-known/openid-configuration':
            return httpx2.Response(200, json=self.document())
        if path == '/keys':
            return httpx2.Response(200, json=self.key_set())
        if path == '/token':
            return self._token(request)
        return httpx2.Response(404)

    def _token(self, request: httpx2.Request) -> httpx2.Response:
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        self.last_token_form = form
        self.last_token_authorization = request.headers.get('authorization', '')
        if self.token_status != 200:
            return httpx2.Response(self.token_status, json={'error': 'invalid_grant'})
        granted = self.granted.pop(form.get('code', ''), None)
        verifier = form.get('code_verifier', '')
        if (
            granted is None
            or form.get('grant_type') != 'authorization_code'
            or s256(verifier) != granted.challenge
            or form.get('redirect_uri') != granted.redirect_uri
        ):
            return httpx2.Response(400, json={'error': 'invalid_grant'})
        body: dict[str, Any] = {'access_token': 'at', 'token_type': 'Bearer', 'expires_in': 60}
        if not self.drop_id_token:
            body['id_token'] = self.mint(granted.claims, key=granted.key, alg=granted.alg)
        return httpx2.Response(200, json=body)

    def mint(
        self,
        claims: dict[str, Any],
        *,
        key: Any = None,
        alg: str = 'RS256',
        header: dict[str, Any] | None = None,
    ) -> str:
        signing = key or self.keys[0]
        head = {'alg': alg, 'kid': signing.kid, **(header or {})}
        return jwt.encode(head, claims, signing, algorithms=[alg])

    def authorize(
        self,
        authorization_url: str,
        *,
        subject: str = 'subject-1',
        claims: dict[str, Any] | None = None,
        key: Any = None,
        alg: str = 'RS256',
    ) -> tuple[str, str]:
        """The person signed in at the provider: answers ``(code, state)`` of the redirect back."""
        query = {k: v[0] for k, v in parse_qs(urlsplit(authorization_url).query).items()}
        self.seen_authorization = query
        now = int(time.time())
        token_claims: dict[str, Any] = {
            'iss': ISSUER,
            'sub': subject,
            'aud': CLIENT_ID,
            'iat': now,
            'exp': now + 300,
            'auth_time': now,
            'nonce': query['nonce'],
            'email': f'{subject}@example.test',
            'email_verified': True,
            'name': 'Provider Person',
        }
        for name, value in (claims or {}).items():
            if value is None:
                token_claims.pop(name, None)
            else:
                token_claims[name] = value
        code = f'code-{len(self.granted) + 1}-{subject}'
        self.granted[code] = Granted(
            nonce=query['nonce'],
            challenge=query['code_challenge'],
            redirect_uri=query['redirect_uri'],
            claims=token_claims,
            key=key or self.keys[0],
            alg=alg,
        )
        return code, query['state']


def other_rsa_key() -> RSAKey:
    """A key with the provider's key id and another key pair: a wrong signature."""
    return _OTHER_RSA

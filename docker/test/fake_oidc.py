"""A test OpenID Connect provider for the claims the gate's real provider cannot carry (docker/test/compose.oidc-claims.yml).

Dex puts only standard claims in an ID token, so it cannot carry the quota claim, and no honest provider signs a token
for another issuer or another audience. The `oidc_claims` row of the chapter 13 gate (scripts/bench/accounts_eval.py)
needs exactly those tokens, signed with the key this provider publishes, to show that the app refuses them. It speaks
the code flow with PKCE S256 (OpenID Connect Core 1.0 section 3.1, RFC 7636) and signs with joserfc, the library the
app verifies with (https://jose.authlib.org/en/guide/jwt/).

There is no login page: the row names the person and the claims in the authorization request, in `fake_*`
parameters no real provider reads, so the whole sign-in is one redirect.

    GET  /idp/.well-known/openid-configuration
    GET  /idp/jwks
    GET  /idp/authorize?...&fake_email=..&fake_sub=..[&fake_claims={json}][&fake_iss=..][&fake_aud=..][&fake_azp=..][&fake_exp=<seconds>]
    POST /idp/token          (code, redirect_uri, code_verifier; client_secret_basic or client_secret_post)
    GET  /idp/logout?post_logout_redirect_uri=..

Environment: FAKE_OIDC_ISSUER (the address the app uses), FAKE_OIDC_PORT, FAKE_OIDC_CLIENT_ID,
FAKE_OIDC_CLIENT_SECRET_FILE.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

from joserfc import jwt
from joserfc.jwk import RSAKey


ISSUER = os.environ.get('FAKE_OIDC_ISSUER', 'http://fake-oidc:5556/idp')
PORT = int(os.environ.get('FAKE_OIDC_PORT', '5556'))
CLIENT_ID = os.environ.get('FAKE_OIDC_CLIENT_ID', 'op-gate')
SECRET_FILE = os.environ.get('FAKE_OIDC_CLIENT_SECRET_FILE', '/run/secrets/oidc_client_secret')
TOKEN_LIFETIME_S = 300
KEY = RSAKey.generate_key(2048, parameters={'kid': 'fake-oidc-1', 'use': 'sig'})
CODES: dict[str, dict[str, Any]] = {}  # code -> the request it was issued for; each is used once


def discovery(issuer: str = ISSUER) -> dict[str, Any]:
    return {
        'issuer': issuer,
        'authorization_endpoint': f'{issuer}/authorize',
        'token_endpoint': f'{issuer}/token',
        'jwks_uri': f'{issuer}/jwks',
        'end_session_endpoint': f'{issuer}/logout',
        'response_types_supported': ['code'],
        'subject_types_supported': ['public'],
        'id_token_signing_alg_values_supported': ['RS256'],
        'token_endpoint_auth_methods_supported': ['client_secret_basic', 'client_secret_post'],
        'code_challenge_methods_supported': ['S256'],
    }


def pkce_ok(challenge: str, verifier: str) -> bool:
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b'=').decode() == challenge


def id_token(request: dict[str, Any], now: int) -> str:
    """The ID token for an authorization request: honest unless the request's ``fake_*`` parameters say otherwise."""
    audience = json.loads(request['fake_aud']) if request.get('fake_aud') else CLIENT_ID
    claims: dict[str, Any] = {
        'iss': request.get('fake_iss') or ISSUER,
        'aud': audience,
        'sub': request['fake_sub'],
        'iat': now,
        'exp': now + int(request.get('fake_exp') or TOKEN_LIFETIME_S),
        'nonce': request['nonce'],
        'email': request['fake_email'],
        'email_verified': True,
        'name': request['fake_email'].split('@')[0],
    }
    if request.get('fake_azp'):
        claims['azp'] = request['fake_azp']
    claims.update(json.loads(request.get('fake_claims') or '{}'))
    return jwt.encode({'alg': 'RS256', 'kid': KEY.kid}, claims, KEY)


def _first(query: dict[str, list[str]]) -> dict[str, str]:
    return {k: v[0] for k, v in query.items()}


class Handler(BaseHTTPRequestHandler):
    def _send(
        self, status: int, body: dict[str, Any] | None = None, location: str | None = None
    ) -> None:
        data = json.dumps(body).encode() if body is not None else b''
        self.send_response(status)
        if location:
            self.send_header('Location', location)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        query = _first(parse_qs(url.query))
        route = url.path.removeprefix(urlparse(ISSUER).path)
        if route == '/.well-known/openid-configuration':
            self._send(200, discovery())
        elif route == '/jwks':
            self._send(200, {'keys': [KEY.as_dict(private=False)]})
        elif route == '/authorize':
            self._authorize(query)
        elif route == '/logout':
            target = query.get('post_logout_redirect_uri')
            self._send(302, location=target) if target else self._send(200, {'logged_out': True})
        else:
            self._send(404, {'error': 'not_found'})

    def _authorize(self, query: dict[str, str]) -> None:
        needed = ('redirect_uri', 'state', 'nonce', 'code_challenge', 'fake_email', 'fake_sub')
        if query.get('client_id') != CLIENT_ID or any(not query.get(n) for n in needed):
            self._send(400, {'error': 'invalid_request'})
            return
        code = secrets.token_urlsafe(24)
        CODES[code] = query
        back = urlencode({'code': code, 'state': query['state']})
        self._send(302, location=f'{query["redirect_uri"]}?{back}')

    def do_POST(self) -> None:
        if urlparse(self.path).path.removeprefix(urlparse(ISSUER).path) != '/token':
            self._send(404, {'error': 'not_found'})
            return
        length = int(self.headers.get('Content-Length') or 0)
        form = _first(parse_qs(self.rfile.read(length).decode()))
        if not self._client_ok(form):
            self._send(401, {'error': 'invalid_client'})
            return
        request = CODES.pop(form.get('code', ''), None)
        if (
            request is None
            or request['redirect_uri'] != form.get('redirect_uri')
            or not pkce_ok(request['code_challenge'], form.get('code_verifier', ''))
        ):
            self._send(400, {'error': 'invalid_grant'})
            return
        self._send(
            200,
            {
                'access_token': secrets.token_urlsafe(24),
                'token_type': 'Bearer',  # nosec B105  the OAuth token type, not a password
                'expires_in': TOKEN_LIFETIME_S,
                'id_token': id_token(request, int(time.time())),
            },
        )

    def _client_ok(self, form: dict[str, str]) -> bool:
        secret = Path(SECRET_FILE).read_text(encoding='utf-8').strip()
        header = self.headers.get('Authorization', '')
        if header.startswith('Basic '):
            given = base64.b64decode(header[6:]).decode().partition(':')
            return given[0] == CLIENT_ID and secrets.compare_digest(given[2], secret)
        return form.get('client_id') == CLIENT_ID and secrets.compare_digest(
            form.get('client_secret', ''), secret
        )

    # the base class logs to stderr; one line per request here
    def log_message(self, *args: object) -> None:
        print(f'fake-oidc {str(args[0]) % args[1:]}')


if __name__ == '__main__':
    ThreadingHTTPServer(('0.0.0.0', PORT), Handler).serve_forever()  # nosec B104  the compose network only

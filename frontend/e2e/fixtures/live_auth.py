"""The sign-in of a live deployment, for every live tool: the owner's key or session.

`OP_API_KEY` is the owner's key, sent as `Authorization: Bearer` by the plain HTTP calls. The login is
`OP_LIVE_OWNER_EMAIL` plus `OP_LIVE_OWNER_PASSWORD_FILE` (a path; the password itself is never an
env var or an argument), or a ready session cookie value in the file `OP_LIVE_SESSION_FILE` (what the
gate's bootstrap row made): the tools sign in once as the owner and the session is what a browser gets, with
or without a key, and what the plain calls send when there is no key. A run that opens pages needs the
login. A half-set login, or an unreadable or empty file, is an error rather than a
silent unauthenticated run. `session_cookie` signs in once per process.

This module is the one reader: the live tier (`e2e/live`), the audit scripts in live mode (`e2e/audit`)
and the live harness of `tests/live` all take their headers from `sign_in_headers`. It uses the standard
library only, so a tool outside the frontend's virtual environment can load it by path.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class LiveAuthError(Exception):
    """The login settings are half set or point at an unusable password file."""


SESSION_COOKIE = '__Host-op_session'
SIGN_IN_PATH = '/curation/auth/login'
_SESSIONS: dict[str, str] = {}
# A 503 sign-in says "try again" (the API refuses while its rate limiter does not answer): asks in all.
SIGN_IN_ASKS = 10


def _set_cookie(request: urllib.request.Request) -> str:
    """The sign-in reply's cookie header, waiting out a 503 as its ``Retry-After`` says."""
    for ask in range(1, SIGN_IN_ASKS + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.headers.get('set-cookie', '')
        except OSError as exc:
            busy = isinstance(exc, urllib.error.HTTPError) and exc.code == 503
            if not busy or ask == SIGN_IN_ASKS:
                raise LiveAuthError(f'the owner could not sign in: {exc}') from exc
            after = exc.headers.get('Retry-After', '')
            time.sleep(min(float(after), 10.0) if after.isdigit() else 1.0)
    raise AssertionError('unreachable')


def session_cookie(base_url: str, environ: dict[str, str] | None = None) -> str | None:
    """The owner's session cookie value for the deployment at `base_url`, or None when no login is
    configured (a key alone is none: a browser cannot send it). Signed in once per process; the password
    is read from its file."""
    env = os.environ if environ is None else environ
    if base_url in _SESSIONS:
        return _SESSIONS[base_url]
    token = None
    if env.get('OP_LIVE_SESSION_FILE'):
        token = _read(env['OP_LIVE_SESSION_FILE'], 'OP_LIVE_SESSION_FILE')
    elif env.get('OP_LIVE_OWNER_EMAIL'):
        password = _read(env.get('OP_LIVE_OWNER_PASSWORD_FILE', ''), 'OP_LIVE_OWNER_PASSWORD_FILE')
        body = json.dumps({'email': env['OP_LIVE_OWNER_EMAIL'], 'password': password}).encode()
        request = urllib.request.Request(
            f'{base_url}{SIGN_IN_PATH}',
            data=body,
            method='POST',
            headers={
                'Content-Type': 'application/json',
                'Origin': env.get('OP_LIVE_ORIGIN', base_url),
            },
        )
        header = _set_cookie(request)
        token = header.split(';', 1)[0].split('=', 1)[1] if '=' in header else None
    if token is None:
        return None
    _SESSIONS[base_url] = token
    return token


def session_cookies(
    base_url: str, environ: dict[str, str] | None = None
) -> list[dict[str, object]]:
    """The cookies of a browser signed in as the owner, as Playwright takes them (`add_cookies`,
    `storage_state`); empty when no login is configured."""
    token = session_cookie(base_url, environ)
    if token is None:
        return []
    return [
        {
            'name': SESSION_COOKIE,
            'value': token,
            'domain': urllib.parse.urlsplit(base_url).hostname or 'localhost',
            'path': '/',
            'secure': True,
            'httpOnly': True,
            'sameSite': 'Lax',
            'expires': -1,
        }
    ]


def _read(path: str, name: str) -> str:
    try:
        value = Path(path).read_text(encoding='utf-8').strip()
    except OSError as exc:
        raise LiveAuthError(f'cannot read {name}: {exc}') from exc
    if not value:
        raise LiveAuthError(f'{name} is empty')
    return value


def sign_in_headers(base_url: str, environ: dict[str, str] | None = None) -> dict[str, str]:
    """The headers of a signed-in plain HTTP call: the key, or the owner's session cookie (a `Secure` cookie
    is not re-sent over http by a cookie jar, so it travels as a `Cookie` header) with an `Origin` the server
    allows (`OP_LIVE_ORIGIN`, else the address itself). Empty when no login is configured."""
    env = os.environ if environ is None else environ
    if env.get('OP_API_KEY'):
        return {'Authorization': f'Bearer {env["OP_API_KEY"]}'}
    token = session_cookie(base_url, env)
    if token is None:
        return {}
    return {'Cookie': f'{SESSION_COOKIE}={token}', 'Origin': env.get('OP_LIVE_ORIGIN', base_url)}

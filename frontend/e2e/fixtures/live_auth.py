"""The login of a live deployment, for every live tool: the owner's key or session, and (until the
installer's basic-auth login is gone) basic-auth credentials.

Accounts (chapter 13): `OP_API_KEY` is the owner's key, sent as `Authorization: Bearer`. Without it the
tools sign in once as the owner: `OP_LIVE_OWNER_EMAIL` plus `OP_LIVE_OWNER_PASSWORD_FILE` (a path, like the
password below), or a ready session cookie value in the file `OP_LIVE_SESSION_FILE` (what the gate's
bootstrap row made). `session_cookie` signs in once per process.

`OP_CROPWRIGHT_LIVE_USER` plus `OP_CROPWRIGHT_LIVE_PASSWORD_FILE` (a path; the password itself is
never an env var or an argument). Neither set means no login. Only one set, or an unreadable or
empty file, is an error rather than a silent unauthenticated run. The live tier (`e2e/live`) and the
audit scripts in live mode (`e2e/audit`) read it through here, so there is one reader.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path


class LiveAuthError(Exception):
    """The login settings are half set or point at an unusable password file."""


def basic_auth(environ: dict[str, str] | None = None) -> tuple[str, str] | None:
    """`(user, password)` from the environment, or None when no login is configured."""
    env = os.environ if environ is None else environ
    user = env.get('OP_CROPWRIGHT_LIVE_USER')
    pw_file = env.get('OP_CROPWRIGHT_LIVE_PASSWORD_FILE')
    if not user and not pw_file:
        return None
    if not user or not pw_file:
        raise LiveAuthError(
            'set both OP_CROPWRIGHT_LIVE_USER and OP_CROPWRIGHT_LIVE_PASSWORD_FILE, or neither'
        )
    try:
        password = Path(pw_file).read_text(encoding='utf-8').rstrip('\r\n')
    except OSError as exc:
        raise LiveAuthError(f'cannot read OP_CROPWRIGHT_LIVE_PASSWORD_FILE: {exc}') from exc
    if not password:
        raise LiveAuthError('OP_CROPWRIGHT_LIVE_PASSWORD_FILE is empty')
    return user, password


def auth_headers(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The `Authorization` header for a plain HTTP read, or no header without a login."""
    creds = basic_auth(environ)
    if creds is None:
        return {}
    token = base64.b64encode(f'{creds[0]}:{creds[1]}'.encode()).decode('ascii')
    return {'Authorization': f'Basic {token}'}


SESSION_COOKIE = '__Host-op_session'
SIGN_IN_PATH = '/curation/auth/login'
_SESSIONS: dict[str, str] = {}


def session_cookie(base_url: str, environ: dict[str, str] | None = None) -> str | None:
    """The owner's session cookie value for the deployment at `base_url`, or None when the tools use a
    key or no login is configured. Signed in once per process; the password is read from its file."""
    env = os.environ if environ is None else environ
    if env.get('OP_API_KEY'):
        return None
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
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                header = reply.headers.get('set-cookie', '')
        except OSError as exc:
            raise LiveAuthError(f'the owner could not sign in: {exc}') from exc
        token = header.split(';', 1)[0].split('=', 1)[1] if '=' in header else None
    if token is None:
        return None
    _SESSIONS[base_url] = token
    return token


def _read(path: str, name: str) -> str:
    try:
        value = Path(path).read_text(encoding='utf-8').strip()
    except OSError as exc:
        raise LiveAuthError(f'cannot read {name}: {exc}') from exc
    if not value:
        raise LiveAuthError(f'{name} is empty')
    return value


def account_headers(base_url: str, environ: dict[str, str] | None = None) -> dict[str, str]:
    """The headers of a signed-in plain HTTP read: the key, or the owner's session cookie."""
    env = os.environ if environ is None else environ
    if env.get('OP_API_KEY'):
        return {'Authorization': f'Bearer {env["OP_API_KEY"]}'}
    token = session_cookie(base_url, env)
    if token is None:
        return {}
    return {'Cookie': f'{SESSION_COOKIE}={token}', 'Origin': env.get('OP_LIVE_ORIGIN', base_url)}

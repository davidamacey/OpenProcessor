"""Basic-auth credentials for a deployment behind the installer's login, for every live tool.

`OP_CROPWRIGHT_LIVE_USER` plus `OP_CROPWRIGHT_LIVE_PASSWORD_FILE` (a path; the password itself is
never an env var or an argument). Neither set means no login. Only one set, or an unreadable or
empty file, is an error rather than a silent unauthenticated run. The live tier (`e2e/live`) and the
audit scripts in live mode (`e2e/audit`) read it through here, so there is one reader.
"""

from __future__ import annotations

import base64
import os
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

#!/usr/bin/env python3
"""Make the install owner's API key for one install or stack of a test round, through the product's own routes.

    round_owner_key.py --base-url URL --out-dir DIR [--setup-cmd CMD ...]

1. runs the setup-link command (`--setup-cmd`, the words of the command, e.g. `<install>/openprocessor user
   setup-link`, or `docker compose -p NAME ... exec -T api python -m scripts.admin.users setup-link
   --no-web-app --api-url URL`) and takes the token of its `/setup/<token>` line;
2. redeems it at the API (`GET` and `POST /curation/auth/setup/{token}/password`, public routes) with a password
   made here; the answer signs the owner in;
3. steps up (`POST /curation/auth/reauth`) and makes a key (`POST /curation/account/api_keys`, scopes: every scope
   a person may hold).

Files in DIR, mode 600, never printed and never on a command line: `owner.key` (the secret), `owner.email`,
`owner.password`. An owner who is already set up (no setup link) signs in with `owner.email` and `owner.password`
of an earlier run in DIR, so a resumed round makes no second key. Exit 0 when `owner.key` exists, 3 on any refusal
(the reason is one line on stderr, with no secret in it).

The routes and bodies are those of `scripts/bench/_accounts_wire.py` and `src/schemas/curation/accounts.py`
(`SetupPasswordRequest`, `ReauthRequest`, `ApiKeyCreate`); the standard library only, so the round needs nothing
installed. The session cookie travels as a `Cookie` header because it is `Secure` and a jar would not send it over
http (the same as `frontend/e2e/fixtures/live_auth.py`).
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import subprocess  # nosec B404  runs the install's own CLI, a command the round names
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final


EXIT_OK: Final = 0
EXIT_REFUSED: Final = 3
SESSION_COOKIE: Final = '__Host-op_session'
API: Final = '/curation'
SETUP_TOKEN: Final = re.compile(r'/setup/([A-Za-z0-9_-]+)')
KEY_PATTERN: Final = re.compile(r'op_[^\s"_]{8}_[A-Za-z0-9_-]{20,}')
# every scope a person's key may hold (src/domain/access.py PERSON_KEY_SCOPES)
SCOPES: Final = (
    'library.read',
    'library.write',
    'upload',
    'curation.read',
    'curation.write',
    'inference',
    'admin',
)
PASSWORD_BYTES: Final = 18
TIMEOUT_S: Final = 60


class RefusedError(Exception):
    """A step the round needs was refused; the message holds no secret."""


def call(
    base: str, method: str, path: str, body: dict[str, Any] | None, headers: dict[str, str]
) -> tuple[int, dict[str, str], str]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f'{base}{path}',
        data=data,
        method=method,
        headers={'Content-Type': 'application/json', 'Origin': base, **headers},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as reply:  # nosec B310
            return reply.status, dict(reply.headers), reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read().decode(errors='replace')
    except OSError as error:
        raise RefusedError(f'{method} {path}: {error}') from error


def session_header(headers: dict[str, str]) -> dict[str, str]:
    cookie = next((v for k, v in headers.items() if k.lower() == 'set-cookie'), '')
    first = cookie.split(';', 1)[0]
    if not first.startswith(f'{SESSION_COOKIE}='):
        raise RefusedError('the answer set no session cookie')
    return {'Cookie': first}


def write_secret(path: Path, text: str) -> None:
    path.write_text(text + '\n', encoding='utf-8')
    path.chmod(0o600)


def setup_token(command: list[str]) -> str | None:
    done = subprocess.run(  # nosec B603  the round's own command, no shell
        command, capture_output=True, text=True, check=False, timeout=300
    )
    found = SETUP_TOKEN.search(done.stdout)
    if found:
        return found.group(1)
    if 'already set up' in done.stderr:
        return None
    raise RefusedError(f'the setup-link command exited {done.returncode} and printed no link')


def redeem(base: str, token: str, password: str) -> tuple[dict[str, str], str]:
    status, _, text = call(base, 'GET', f'{API}/auth/setup/{token}', None, {})
    if status != 200:
        raise RefusedError(f'the setup link answered {status}')
    info = json.loads(text)
    body: dict[str, Any] = {'password': password}
    email = info.get('email') or 'owner@round.test'
    if info.get('email_editable'):
        body['email'] = email
    status, headers, _ = call(base, 'POST', f'{API}/auth/setup/{token}/password', body, {})
    if status != 200:
        raise RefusedError(f'choosing the owner password answered {status}')
    return session_header(headers), str(email)


def sign_in(base: str, email: str, password: str) -> dict[str, str]:
    status, headers, _ = call(
        base, 'POST', f'{API}/auth/login', {'email': email, 'password': password}, {}
    )
    if status != 200:
        raise RefusedError(f'signing in as the owner answered {status}')
    return session_header(headers)


def make_key(base: str, session: dict[str, str], password: str) -> str:
    # The step-up issues a new session (the old token stops working), so the key is made with the cookie it sets.
    status, headers, _ = call(base, 'POST', f'{API}/auth/reauth', {'password': password}, session)
    if status not in (200, 204):
        raise RefusedError(f'the step-up answered {status}')
    session = session_header(headers)
    status, _, text = call(
        base,
        'POST',
        f'{API}/account/api_keys',
        {'name': 'round owner key', 'scopes': list(SCOPES)},
        session,
    )
    found = KEY_PATTERN.search(text)
    if status not in (200, 201) or not found:
        raise RefusedError(f'making the key answered {status}')
    return found.group(0)


def run(base: str, out_dir: Path, setup_cmd: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    key_file, email_file, password_file = (
        out_dir / name for name in ('owner.key', 'owner.email', 'owner.password')
    )
    if key_file.is_file():
        return
    token = setup_token(setup_cmd) if setup_cmd else None
    if token is None:
        if not (email_file.is_file() and password_file.is_file()):
            raise RefusedError(
                'the owner is set up already and this folder holds no owner.email/password'
            )
        email = email_file.read_text(encoding='utf-8').strip()
        password = password_file.read_text(encoding='utf-8').strip()
        session = sign_in(base, email, password)
    else:
        password = secrets.token_urlsafe(PASSWORD_BYTES)
        session, email = redeem(base, token, password)
        write_secret(password_file, password)
        write_secret(email_file, email)
    write_secret(key_file, make_key(base, session, password))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--base-url', required=True, help='the API address, e.g. http://127.0.0.1:4703'
    )
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument(
        '--setup-cmd',
        nargs=argparse.REMAINDER,
        default=[],
        help='the words of the setup-link command',
    )
    args = parser.parse_args(argv)
    try:
        run(args.base_url.rstrip('/'), args.out_dir, args.setup_cmd)
    except (RefusedError, json.JSONDecodeError, subprocess.SubprocessError) as error:
        print(f'round_owner_key: {error}', file=sys.stderr)
        return EXIT_REFUSED
    return EXIT_OK


if __name__ == '__main__':
    sys.exit(main())

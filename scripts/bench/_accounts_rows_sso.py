"""Rows about other ways in: single sign-on through the Dex overlay, and passkeys in a browser (lane EK13)."""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404  fixed argv lists, no shell
import time
import xml.etree.ElementTree as ET  # nosec B405  the kit's own JUnit file, written by the pytest it just ran
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from scripts.bench import (
    _accounts_dex as dex,
    _accounts_judge_creds as judge,
    _accounts_wire as wire,
)
from scripts.bench._accounts_rows_access import add_person


if TYPE_CHECKING:
    from scripts.bench._accounts_ctx import Ctx
    from scripts.bench._accounts_http import Client, Reply

DEX_RETRIES = 5
DEX_RETRY_SECONDS = 3.0
PASSKEY_TIMEOUT = 1800
FRONTEND = Path(__file__).resolve().parents[2] / 'frontend'
PASSKEY_TEST = 'e2e/live/test_passkeys_live.py'


def _passwords(ctx: Ctx) -> dict[str, str]:
    return dict(json.loads((ctx.work / 'state' / 'dex.json').read_text()))


def _role(client: Client) -> str | None:
    found = _find(client.send('GET', wire.SESSION).json(), 'role')
    return str(found) if found else None


def _find(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find(value, key)
            if found is not None:
                return found
    return None


def _start(client: Client) -> str:
    reply = client.send('GET', wire.OIDC_START, params={'return_to': '/'})
    if reply.status != 303:
        raise RuntimeError(f'oidc start answered {reply.status} {reply.error}')
    return reply.headers['location']


def _authorize(ctx: Ctx, name: str, auth_url: str) -> str:
    """Dex's login, with a few tries: Dex has just restarted when its groups were changed."""
    last: RuntimeError | None = None
    for _ in range(DEX_RETRIES):
        try:
            return dex.authorize(
                ctx.stack,
                ctx.options.py_service,
                auth_url,
                f'{name}@example.test',
                _passwords(ctx)[name],
            )
        except RuntimeError as exc:
            last = exc
            time.sleep(DEX_RETRY_SECONDS)
    raise RuntimeError(f'Dex did not answer: {last}')


def _callback(client: Client, location: str) -> Reply:
    target = urlparse(location)
    return client.send('GET', f'{target.path}?{target.query}')


def _refused(reply: Reply) -> bool:
    cookie = any(c.startswith(wire.COOKIE) for c in reply.set_cookies)
    return not cookie and (reply.status != 303 or 'error' in reply.headers.get('location', ''))


def sign_in(ctx: Ctx, name: str) -> tuple[Client, Reply]:
    client = ctx.new_client()
    return client, _callback(client, _authorize(ctx, name, _start(client)))


def _set_groups(ctx: Ctx, name: str, groups: list[str]) -> None:
    """Rewrite the provider's config (the stack was started with ``OP_TEST_DEX_DIR`` on this folder) and restart it."""
    folder = ctx.options.extra.get('dex_dir')
    if not folder:
        raise RuntimeError('--dex-dir (the folder OP_TEST_DEX_DIR points at) is required')
    path = Path(folder) / 'config.yaml'
    base = (
        Path(__file__).resolve().parents[2] / 'docker' / 'test' / 'dex' / 'config.yaml'
    ).read_text()
    path.write_text(dex.with_groups(base, name, groups))
    ctx.stack.compose('restart', 'dex')


def row_oidc(ctx: Ctx) -> dict[str, Any]:
    o: dict[str, Any] = {}
    _set_groups(ctx, 'c', [])
    client, reply = sign_in(ctx, 'c')
    o['auto_create'] = reply.status == 303 and _role(client) == 'user'
    _set_groups(ctx, 'c', [dex.ADMIN_GROUP])
    client, _ = sign_in(ctx, 'c')
    o['role_up'] = _role(client) == 'admin'
    _set_groups(ctx, 'c', [])
    client, _ = sign_in(ctx, 'c')
    o['role_down'] = _role(client) == 'user'
    owner_row = ctx.stack.query(
        'update users set oidc_issuer = {iss}, oidc_subject = {sub} where is_owner returning user_key',
        iss=dex.DEX_ISSUER,
        sub=dex.subject(dex.user_id('a')),
    )
    client, _ = sign_in(ctx, 'a')
    kept = ctx.stack.query("select role, is_owner from users where is_owner and state = 'active'")
    o['owner_kept'] = bool(owner_row) and kept == [['admin', 't']]
    first = ctx.new_client()
    state_url = _authorize(ctx, 'c', _start(first))
    _callback(first, state_url)
    o['replayed_state'] = _refused(_callback(first, state_url))
    one, two = ctx.new_client(), ctx.new_client()
    url_one, url_two = _start(one), _start(two)
    swapped = _authorize(ctx, 'c', url_two)
    stolen = urlparse(_authorize(ctx, 'c', url_one))
    forged = f'{urlparse(swapped).path}?code={_query(swapped, "code")}&state={_query(stolen.geturl(), "state")}'
    o['wrong_nonce'] = _refused(one.send('GET', forged))
    started = ctx.new_client()
    o['unbound_browser'] = _refused(
        _callback(ctx.new_client(), _authorize(ctx, 'c', _start(started)))
    )
    out = client.send('POST', wire.LOGOUT)
    o['end_session'] = 'logout' in out.text and 'dex' in out.text
    o['owed'] = [
        'quota_claim: Dex carries no numeric custom claim; a provider that does (Keycloak) is needed',
        'foreign_issuer_and_audience: needs a provider that signs a forged token; covered by the auth unit tests',
    ]
    return judge.judge_oidc(o)


def _query(url: str, name: str) -> str:
    from urllib.parse import parse_qs

    return parse_qs(urlparse(url).query).get(name, [''])[0]


def row_passkeys(ctx: Ctx) -> dict[str, Any]:
    """The browser test on the HTTPS origin, with a person and the owner's login passed as password files."""
    person = add_person(ctx, 'k1')
    owner = ctx.people['a']
    folder = ctx.work / 'state'
    pw_files = {}
    for who, p in (('user', person), ('admin', owner)):
        target = folder / f'passkey_{who}.pw'
        target.write_text(p.password)
        target.chmod(0o600)
        pw_files[who] = target
    junit = ctx.work / 'passkeys_junit.xml'
    env = {
        **os.environ,
        'OP_CROPWRIGHT_LIVE_URL': ctx.options.app_url, 'OP_PASSKEY_USER': person.email,
        'OP_PASSKEY_PASSWORD_FILE': str(pw_files['user']), 'OP_PASSKEY_ADMIN': owner.email,
        'OP_PASSKEY_ADMIN_PASSWORD_FILE': str(pw_files['admin']),
    }  # fmt: skip
    argv = [
        'e2e/.venv/bin/python',
        '-m',
        'pytest',
        PASSKEY_TEST,
        '-q',
        '-m',
        'writes',
        f'--junitxml={junit}',
    ]
    subprocess.run(
        argv,
        cwd=FRONTEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=PASSKEY_TIMEOUT,
        check=False,
    )  # nosec B603  fixed argv
    return judge.judge_passkeys(junit_counts(junit))


def junit_counts(path: Path) -> dict[str, int]:
    """``tests``, ``failures``, ``errors`` and ``skipped`` of a JUnit file; empty when there is none."""
    if not path.is_file():
        return {}
    suite = ET.parse(path).getroot()  # nosec B314  the file pytest has just written
    node = suite if suite.tag == 'testsuite' else suite.find('testsuite')
    if node is None:
        return {}
    return {k: int(node.get(k, 0)) for k in ('tests', 'failures', 'errors', 'skipped')}

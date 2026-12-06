"""The gate's test provider: its users, its subject encoding and the login the kit drives (lane EK13).

Dex is on the compose network only, so the browser steps run inside an API container (which resolves ``dex``)
and stop at the redirect back to the app; the app's own steps run from the host with the person's cookie jar.
"""

from __future__ import annotations

import base64
import json
import secrets
import shlex
from typing import TYPE_CHECKING

from scripts.bench._accounts_direct import run_snippet


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench._accounts_stack import Stack

USERS = ('a', 'b', 'c')
CONNECTOR = 'local'  # the password database's connector id, the second field of Dex's subject
DEX_ISSUER = 'http://dex:5556/dex'
DEX_BASE = DEX_ISSUER.rsplit('/dex', 1)[0]
ADMIN_GROUP = 'openprocessor-admin'
DEFAULT_ORIGIN = 'https://localhost:5184'  # the origin docker/test/dex/config.yaml is written for

# Steps one request at a time with a cookie jar, never following a redirect to the app; prints the last Location.
SNIPPET = """
import http.cookiejar, json, re, sys, urllib.parse, urllib.request
a = json.loads(sys.argv[1])
class Stop(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None
jar = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar), Stop)
def fetch(url, data=None):
    req = urllib.request.Request(url, data=data)
    try:
        r = opener.open(req, timeout=20)
        return r.status, r.read().decode(), r.headers.get('Location')
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers.get('Location')
url, post = a['url'], None
for _ in range(10):
    status, body, loc = fetch(url, post)
    post = None
    if status in (301, 302, 303, 307) and loc:
        url = urllib.parse.urljoin(url, loc)
        if not url.startswith(a['dex']):
            break
        continue
    form = re.search(r'<form[^>]*\\saction="([^"]*)"', body, re.I)
    if not form or a.get('sent'):
        break
    url = urllib.parse.urljoin(url, form.group(1).replace('&amp;', '&'))
    post = urllib.parse.urlencode({'login': a['login'], 'password': a['password']}).encode()
    a['sent'] = True
print(json.dumps({'location': url}))
"""


def subject(user_id: str, connector: str = CONNECTOR) -> str:
    """Dex's ``sub``: the protobuf ``IDTokenSubject`` (user_id = 1, conn_id = 2), base64url without padding."""
    parts = b''.join(
        bytes([tag, len(v.encode())]) + v.encode()
        for tag, v in ((0x0A, user_id), (0x12, connector))
    )
    return base64.urlsafe_b64encode(parts).rstrip(b'=').decode()


def user_id(name: str) -> str:
    return f'00000000-0000-4000-8000-00000000000{name}'


def with_origin(config: str, origin: str) -> str:
    """``config`` with the redirect addresses on ``origin`` (the harness's own, for example ``https://localhost:5438``)
    instead of the default one the file is written for. Dex does not expand environment variables in
    ``staticClients``, so the kit renders the file."""
    if DEFAULT_ORIGIN not in config:
        raise ValueError(f'the Dex config has no {DEFAULT_ORIGIN} address to move')
    return config.replace(DEFAULT_ORIGIN, origin.rstrip('/'))


def run_user_id(run: str) -> str:
    return f'00000000-0000-4000-8000-{run:0>12}'


def with_run_user(
    config: str, *, email: str, run: str, password_hash: str, groups: list[str]
) -> str:
    """``config`` with one more static user, made for one run so its first sign-in is always a first sign-in."""
    entry = (
        f'  - email: {email}\n'
        f'    hash: "{password_hash}"\n'
        f'    username: run-{run}\n'
        f'    userID: {run_user_id(run)}\n'
    )
    if groups:
        entry += f'    groups: [{", ".join(groups)}]\n'
    return (config if config.endswith('\n') else config + '\n') + entry


def password_hash(password: str) -> str:
    import bcrypt

    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def make_env(work: Path) -> dict[str, str]:
    """Random passwords for Dex's three users (kept in a 0600 file) and the bcrypt hashes Dex reads from its environment."""
    passwords = {n: secrets.token_urlsafe(18) for n in USERS}
    target = work / 'state' / 'dex.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(passwords))
    target.chmod(0o600)
    env = {f'DEX_HASH_{n.upper()}': password_hash(p) for n, p in passwords.items()}
    return {**env, 'OP_TEST_OIDC_SECRET': secrets.token_hex(24)}


def env_lines(env: dict[str, str]) -> str:
    return '\n'.join(f'export {k}={shlex.quote(v)}' for k, v in env.items())


def authorize(
    stack: Stack,
    service: str,
    auth_url: str,
    email: str,
    password: str,
    *,
    provider_base: str = DEX_BASE,
) -> str:
    """Follow ``auth_url`` inside the network and sign in at the provider (Dex unless ``provider_base`` names another);
    the redirect URL back to the app (code and state)."""
    args = {'url': auth_url, 'login': email, 'password': password, 'dex': provider_base}
    out = run_snippet(stack, service, SNIPPET, args)
    return str(json.loads(out)['location'])

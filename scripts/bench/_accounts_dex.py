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
ADMIN_GROUP = 'openprocessor-admin'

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


def with_groups(config: str, name: str, groups: list[str]) -> str:
    """``config`` (Dex's YAML) with ``groups`` on the static user ``name``; no groups leaves the file as it is."""
    anchor = f'    userID: {user_id(name)}\n'
    if anchor not in config:
        raise ValueError(f'no static user {name!r} in the Dex config')
    return (
        config.replace(anchor, anchor + f'    groups: [{", ".join(groups)}]\n')
        if groups
        else config
    )


def make_env(work: Path) -> dict[str, str]:
    """Random passwords for Dex's three users (kept in a 0600 file) and the bcrypt hashes Dex reads from its environment."""
    import bcrypt

    passwords = {n: secrets.token_urlsafe(18) for n in USERS}
    target = work / 'state' / 'dex.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(passwords))
    target.chmod(0o600)
    env = {
        f'DEX_HASH_{n.upper()}': bcrypt.hashpw(p.encode(), bcrypt.gensalt()).decode()
        for n, p in passwords.items()
    }
    return {**env, 'OP_TEST_OIDC_SECRET': secrets.token_hex(24)}


def env_lines(env: dict[str, str]) -> str:
    return '\n'.join(f'export {k}={shlex.quote(v)}' for k, v in env.items())


def authorize(stack: Stack, service: str, auth_url: str, email: str, password: str) -> str:
    """Follow ``auth_url`` inside the network and sign in at Dex; the redirect URL back to the app (code and state)."""
    args = {
        'url': auth_url,
        'login': email,
        'password': password,
        'dex': DEX_ISSUER.rsplit('/dex', 1)[0],
    }
    out = run_snippet(stack, service, SNIPPET, args)
    return str(json.loads(out)['location'])

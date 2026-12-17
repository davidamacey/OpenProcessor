"""`scripts/test/lib/round_owner_key.py`: the round makes each install's owner key through the product's own routes.

A small HTTP server stands in for the API (the routes and bodies are those of `src/schemas/curation/accounts.py`); the
setup-link command is a script that prints a link, as `./openprocessor user setup-link` does.
"""

from __future__ import annotations

import json
import re
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'test' / 'lib' / 'round_owner_key.py'
KEY = 'op_abcdefgh_' + 'k' * 24
COOKIE = '__Host-op_session=session-value'
# The step-up issues a new session and the old token stops working (src/routers/curation/auth.py `reauth`).
STEPPED_UP_COOKIE = '__Host-op_session=stepped-up-value'


class Api(BaseHTTPRequestHandler):
    seen: list[tuple[str, str, dict[str, str], Any]] = []
    owner_set_up = False
    refuse_reauth = False

    def log_message(self, *_args: object) -> None:
        return

    def _body(self) -> Any:
        length = int(self.headers.get('content-length') or 0)
        return json.loads(self.rfile.read(length)) if length else None

    def _send(self, status: int, body: Any = None, cookie: str | None = None) -> None:
        self.send_response(status)
        if cookie:
            self.send_header('set-cookie', f'{cookie}; Path=/; Secure; HttpOnly')
        data = b'' if body is None else json.dumps(body).encode()
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _record(self) -> Any:
        body = self._body()
        Api.seen.append((self.command, self.path, dict(self.headers), body))
        return body

    def do_GET(self) -> None:
        self._record()
        if self.path.startswith('/curation/auth/setup/'):
            self._send(200, {'email': None, 'email_editable': True})
        else:
            self._send(404)

    def do_POST(self) -> None:
        body = self._record()
        path = self.path
        if path.endswith('/password'):
            Api.owner_set_up = True
            self._send(200, {}, cookie=COOKIE)
        elif path == '/curation/auth/login':
            self._send(200, {}, cookie=COOKIE)
        elif path == '/curation/auth/reauth':
            ok = self.headers.get('cookie') == COOKIE and not Api.refuse_reauth and body
            self._send(204, cookie=STEPPED_UP_COOKIE) if ok else self._send(401)
        elif path == '/curation/account/api_keys':
            if self.headers.get('cookie') == STEPPED_UP_COOKIE:
                self._send(201, {'key': {'key_id': 'k1'}, 'secret': KEY})
            else:
                self._send(401)
        else:
            self._send(404)


@pytest.fixture
def api() -> Any:
    Api.seen = []
    Api.owner_set_up = False
    Api.refuse_reauth = False
    server = HTTPServer(('127.0.0.1', 0), Api)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown()


def link_command(tmp_path: Path, text: str) -> list[str]:
    script = tmp_path / 'setup_link.sh'
    script.write_text(f'#!/bin/bash\necho x >> {tmp_path}/ran\n{text}\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return [str(script)]


def make(base: str, out: Path, command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--base-url',
            base,
            '--out-dir',
            str(out),
            '--setup-cmd',
            *command,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_the_owner_key_is_made_through_the_setup_link_and_the_account_routes(
    api: str, tmp_path: Path
) -> None:
    out = tmp_path / 'keys'
    done = make(api, out, link_command(tmp_path, 'echo "http://127.0.0.1:5184/setup/tok-123_AB"'))
    assert done.returncode == 0, done.stderr
    assert (out / 'owner.key').read_text().strip() == KEY
    assert (out / 'owner.email').read_text().strip() == 'owner@round.test'
    for name in ('owner.key', 'owner.password', 'owner.email'):
        assert stat.S_IMODE((out / name).stat().st_mode) == 0o600
    assert KEY not in done.stdout + done.stderr
    routes = [(method, path) for method, path, _, _ in Api.seen]
    assert routes == [
        ('GET', '/curation/auth/setup/tok-123_AB'),
        ('POST', '/curation/auth/setup/tok-123_AB/password'),
        ('POST', '/curation/auth/reauth'),
        ('POST', '/curation/account/api_keys'),
    ]


def test_the_requests_carry_the_origin_the_session_and_every_scope_a_person_may_hold(
    api: str, tmp_path: Path
) -> None:
    make(api, tmp_path / 'keys', link_command(tmp_path, 'echo "/setup/tok"'))
    by_path = {path: (headers, body) for _, path, headers, body in Api.seen}
    headers, body = by_path['/curation/account/api_keys']
    assert headers['Origin'] == api
    assert headers['Cookie'] == STEPPED_UP_COOKIE
    assert set(body['scopes']) == {
        'library.read',
        'library.write',
        'upload',
        'curation.read',
        'curation.write',
        'inference',
        'admin',
    }
    password = (tmp_path / 'keys' / 'owner.password').read_text().strip()
    assert by_path['/curation/auth/setup/tok/password'][1] == {
        'password': password,
        'email': 'owner@round.test',
    }
    assert len(password) >= 20


def test_a_second_run_in_the_same_folder_makes_no_second_key(api: str, tmp_path: Path) -> None:
    out = tmp_path / 'keys'
    command = link_command(tmp_path, 'echo "/setup/tok"')
    assert make(api, out, command).returncode == 0
    calls = len(Api.seen)
    assert make(api, out, command).returncode == 0
    assert len(Api.seen) == calls
    assert (tmp_path / 'ran').read_text().count('x') == 1


def test_an_owner_who_is_set_up_already_signs_in_with_the_password_of_the_earlier_run(
    api: str, tmp_path: Path
) -> None:
    out = tmp_path / 'keys'
    out.mkdir()
    (out / 'owner.email').write_text('owner@round.test\n')
    (out / 'owner.password').write_text('earlier-password\n')
    command = link_command(tmp_path, 'echo "no link: the owner has already set up" >&2; exit 1')
    done = make(api, out, command)
    assert done.returncode == 0, done.stderr
    assert (out / 'owner.key').read_text().strip() == KEY
    assert ('POST', '/curation/auth/login') in [(m, p) for m, p, _, _ in Api.seen]


def test_a_refused_step_up_is_exit_3_and_names_no_secret(api: str, tmp_path: Path) -> None:
    Api.refuse_reauth = True
    done = make(api, tmp_path / 'keys', link_command(tmp_path, 'echo "/setup/tok"'))
    assert done.returncode == 3
    assert 'step-up answered 401' in done.stderr
    assert not (tmp_path / 'keys' / 'owner.key').exists()
    password = (tmp_path / 'keys' / 'owner.password').read_text().strip()
    assert password not in done.stderr


def test_a_command_that_prints_no_link_is_exit_3(api: str, tmp_path: Path) -> None:
    done = make(api, tmp_path / 'keys', link_command(tmp_path, 'echo nothing; exit 2'))
    assert done.returncode == 3
    assert 'printed no link' in done.stderr


def test_the_token_pattern_is_the_one_of_the_accounts_kit() -> None:
    kit = (SCRIPT.parents[2] / 'bench' / '_accounts_rows_access.py').read_text()
    assert "re.compile(r'/setup/([A-Za-z0-9_-]+)')" in kit
    assert re.search(
        r"SETUP_TOKEN: Final = re.compile\(r'/setup/\(\[A-Za-z0-9_-\]\+\)'\)", SCRIPT.read_text()
    )

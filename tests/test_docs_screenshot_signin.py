"""The docs screenshot capture signs in like every other live tool
(``frontend/e2e/fixtures/live_auth.py``): a kept install answers no call and shows no page without
an account."""

from __future__ import annotations

import importlib
import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / 'frontend' / 'scripts'
sys.path.insert(0, str(SCRIPTS))

capture = importlib.import_module('capture_docs_screenshots')
docs_screenshot_fixtures = importlib.import_module('docs_screenshot_fixtures')
ctx = importlib.import_module('docs_screenshots.ctx')
seed = importlib.import_module('docs_screenshots.seed')


EMAIL, PASSWORD, TOKEN = 'owner@round.test', 'a-test-password', 'tok123'
COOKIE = f'__Host-op_session={TOKEN}'
KEY = 'Bearer op_k'
PROJECTS = {'projects': [{'slug': 'default'}, {'slug': 'coco-sample'}]}


class _Install(BaseHTTPRequestHandler):
    """An install that requires sign-in: the login route, and 401 for every other call without the
    session."""

    def _reply(self, status: int, body: dict[str, Any], cookie: str = '') -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        if cookie:
            self.send_header('Set-Cookie', f'{cookie}; Path=/; Secure; HttpOnly')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.headers.get('Cookie') != COOKIE and self.headers.get('Authorization') != KEY:
            self._reply(401, {'error': 'authentication_required'})
            return
        self._reply(200, PROJECTS)

    def do_POST(self) -> None:
        sent = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if sent == {'email': EMAIL, 'password': PASSWORD}:
            self._reply(200, {}, COOKIE)
        else:
            self._reply(401, {})

    def log_message(self, *_args: object) -> None:
        pass


@pytest.fixture
def install() -> Iterator[str]:
    server = ThreadingHTTPServer(('127.0.0.1', 0), _Install)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def no_login(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        'OP_API_KEY',
        'OP_LIVE_SESSION_FILE',
        'OP_LIVE_OWNER_EMAIL',
        'OP_LIVE_OWNER_PASSWORD_FILE',
        'OP_LIVE_ORIGIN',
        'SSL_CERT_FILE',
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def login(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret = tmp_path / 'owner.password'
    secret.write_text(f'{PASSWORD}\n')
    monkeypatch.setenv('OP_LIVE_OWNER_EMAIL', EMAIL)
    monkeypatch.setenv('OP_LIVE_OWNER_PASSWORD_FILE', str(secret))


class _Page:
    url = 'http://127.0.0.1/p/coco-sample/dashboard'

    def locator(self, _selector: str) -> MagicMock:
        return MagicMock(count=lambda: 0)  # no error page

    def screenshot(self, path: str, **_kw: object) -> None:
        Path(path).write_bytes(b'png')

    def __getattr__(self, name: str) -> Any:
        return lambda *_a, **_kw: None


class _Browser:
    def __init__(self) -> None:
        self.pages: list[dict[str, Any]] = []

    def new_page(self, **options: Any) -> _Page:
        self.pages.append(options)
        return _Page()

    def close(self) -> None:
        pass


@pytest.fixture
def fake_browser(monkeypatch: pytest.MonkeyPatch) -> _Browser:
    fake = _Browser()

    class _Playwright:
        chromium = type('Chromium', (), {'launch': staticmethod(lambda **_kw: fake)})

        def __enter__(self) -> _Playwright:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

    monkeypatch.setattr(capture, 'sync_playwright', _Playwright)
    return fake


def _run(monkeypatch: pytest.MonkeyPatch, base: str, out: Path) -> int:
    argv = ['capture', '--base-url', base, '--project', 'coco-sample', '--out', str(out)]
    argv += ['--public-projects', 'coco-sample', '--only', 'dashboard', '--widths', '800']
    monkeypatch.setattr(sys, 'argv', argv)
    return capture.main()


def test_the_capture_signs_in_and_its_pages_carry_the_session(
    install: str,
    login: None,
    fake_browser: _Browser,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert _run(monkeypatch, install, tmp_path / 'shots') == 0
    (page,) = fake_browser.pages
    (cookie,) = page['storage_state']['cookies']
    assert (cookie['name'], cookie['value'], cookie['domain']) == (
        '__Host-op_session',
        TOKEN,
        '127.0.0.1',
    )
    assert (tmp_path / 'shots' / 'dashboard-800.png').exists()


@pytest.mark.parametrize('key', ['', 'op_k'], ids=['nothing', 'a-key-only'])
def test_an_install_that_needs_sign_in_is_refused_without_a_login(
    install: str,
    fake_browser: _Browser,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    key: str,
) -> None:
    """A browser cannot send a key: without a login every picture would be the sign-in screen."""
    monkeypatch.setenv('OP_API_KEY', key)
    with pytest.raises(SystemExit, match='OP_LIVE_OWNER_EMAIL'):
        _run(monkeypatch, install, tmp_path / 'shots')
    assert fake_browser.pages == []


def test_the_calls_of_the_states_and_the_seeding_are_signed_in(install: str, login: None) -> None:
    assert ctx.api_get(install, '/curation/projects') == PROJECTS
    assert seed.make_call(install)('GET', '/projects', None) == (200, PROJECTS)
    assert docs_screenshot_fixtures.call(install, 'GET', '/projects') == (200, PROJECTS)

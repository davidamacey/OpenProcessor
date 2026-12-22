"""The harness, not Chromium's network stack, loads the app's own files.

Guards the fix for the intermittent "first element never appears" flake:
Chromium fails every request still queued for a socket with
`net::ERR_NETWORK_CHANGED` when the host's network changes (a docker
container starting or stopping on this machine is enough). The SPA's ~60
boot chunks queue behind 6 connections, so one such event failed a chunk
import and left the page at SvelteKit's "500 Internal Error". The `stub`
fixture now fulfills every app-origin request through `route.fetch()`
(`serve_app_through_harness`, e2e/harness/assets.py), which never touches the
browser's socket pool. If that routing is removed or its pattern stops
matching, this test fails.
"""

from __future__ import annotations

from types import SimpleNamespace
from urllib.parse import urlparse

from harness.assets import _answer, fetch_app_asset
from harness.constants import ACTION_TIMEOUT_MS, API_PREFIX
from harness.screens import shot


def test_every_app_origin_request_is_fulfilled_by_the_harness(stub, page, app_url):
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/models/status(\?|$)', {'models': []})

    origin = urlparse(app_url).netloc
    app_requests: list[str] = []

    def record(request) -> None:
        url = urlparse(request.url)
        if url.netloc == origin and not url.path.startswith(f'{API_PREFIX}/'):
            app_requests.append(request.url)

    page.on('requestfinished', record)
    page.goto(f'{app_url}/p/default/models')
    page.get_by_role('heading', name='Models').wait_for(timeout=ACTION_TIMEOUT_MS)

    served = stub.app_assets.served
    assert stub.app_assets.errors == []
    assert f'{app_url}/p/default/models' in served
    chunks = [u for u in served if '/_app/immutable/' in u and u.endswith('.js')]
    assert len(chunks) >= 10, served
    missed = [u for u in app_requests if u not in served]
    assert missed == [], f'app-origin requests loaded by the browser itself: {missed}'


def test_a_request_with_a_doubled_content_type_is_refused(stub, page, app_url):
    """A name sent twice in another case reaches the server as one joined value, and FastAPI
    then does not parse the JSON body. The stub answers 415 and records it."""
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/models/status(\?|$)', {'models': []})
    stub.on('POST', r'/probe(\?|$)', {'ok': True})
    page.goto(f'{app_url}/p/default/models')
    page.get_by_role('heading', name='Models').wait_for(timeout=ACTION_TIMEOUT_MS)

    send = (
        "async ([url, headers]) => (await fetch(url, {method: 'POST', headers, body: '{}'})).status"
    )
    url = f'{API_PREFIX}/probe'
    single = [['content-type', 'application/json']]
    doubled = [['content-type', 'application/json'], ['Content-Type', 'application/json']]

    assert page.evaluate(send, [url, single]) == 200
    assert stub.bad_content_types == []
    assert page.evaluate(send, [url, doubled]) == 415
    assert len(stub.bad_content_types) == 1
    assert 'application/json, application/json' in stub.bad_content_types[0]
    stub.bad_content_types.clear()


def test_a_screenshot_at_other_widths_leaves_the_viewport_of_the_test(page, tmp_path, monkeypatch):
    """A test that narrows the page to a phone, takes screenshots and goes on must still be on a
    phone, as it is when no screenshot directory is set."""
    monkeypatch.setenv('OP_E2E_SHOT_DIR', str(tmp_path))
    page.set_viewport_size({'width': 430, 'height': 900})

    shot(page, 'probe', widths=(1440, 430))

    assert page.viewport_size == {'width': 430, 'height': 900}
    assert sorted(p.name for p in tmp_path.iterdir()) == ['probe-1440.png', 'probe-430.png']


class _FlakyRoute:
    """Stands in for a Playwright route whose first `fail` fetches raise."""

    def __init__(self, error: str, fail: int) -> None:
        self.error, self.fail, self.calls = error, fail, 0

    def fetch(self, **_kw):
        self.calls += 1
        if self.calls <= self.fail:
            raise Exception(self.error)
        return 'response'


def test_a_connection_reset_on_an_app_file_is_retried():
    """CI flake: `vite preview` closed an idle keep-alive socket and one boot
    chunk failed with `read ECONNRESET`, aborting the page's first load."""
    route = _FlakyRoute('Route.fetch: read ECONNRESET', fail=2)
    assert fetch_app_asset(route) == 'response'
    assert route.calls == 3


def test_a_socket_hang_up_on_an_app_file_is_retried():
    """Same closed keep-alive socket, other spelling: a slow runner got
    `socket hang up` on a boot chunk and the page failed to import it."""
    route = _FlakyRoute('Route.fetch: socket hang up', fail=2)
    assert fetch_app_asset(route) == 'response'
    assert route.calls == 3


def test_a_persistent_reset_and_other_errors_still_surface():
    import pytest

    stuck = _FlakyRoute('Route.fetch: read ECONNRESET', fail=99)
    with pytest.raises(Exception, match='ECONNRESET'):
        fetch_app_asset(stuck)
    assert stuck.calls == 3

    refused = _FlakyRoute('Route.fetch: connect ECONNREFUSED', fail=99)
    with pytest.raises(Exception, match='ECONNREFUSED'):
        fetch_app_asset(refused)
    assert refused.calls == 1


class _ServedRoute:
    """A route whose file is `status` with a body that counts the fetches."""

    def __init__(self, url: str, status: int = 200) -> None:
        self.request = SimpleNamespace(url=url)
        self.status, self.calls = status, 0

    def fetch(self, **_kw):
        self.calls += 1
        return SimpleNamespace(
            status=self.status,
            headers={'content-type': 'text/javascript', 'content-encoding': 'gzip'},
            body=lambda: b'export {}',
        )


def test_a_content_hashed_file_is_fetched_once_and_nothing_else_is_kept(monkeypatch):
    """A page (`/p/...`) and a failed fetch must be asked for again: only an answer that can never
    change may come from memory."""
    monkeypatch.setattr('harness.assets._immutable_files', {})
    hashed = _ServedRoute('http://app/_app/immutable/chunks/a1b2.js')
    first = _answer(hashed)
    assert _answer(hashed) is first
    assert hashed.calls == 1
    assert first == {
        'status': 200,
        'headers': {'content-type': 'text/javascript'},
        'body': b'export {}',
    }

    page = _ServedRoute('http://app/p/default/models')
    missing = _ServedRoute('http://app/_app/immutable/chunks/gone.js', status=404)
    for route in (page, missing):
        assert _answer(route)['response'].status == route.status
        _answer(route)
        assert route.calls == 2

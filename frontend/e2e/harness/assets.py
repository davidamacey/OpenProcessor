"""Serving the app's own files through Playwright's HTTP client."""

from __future__ import annotations

import contextlib
from typing import Any


class AppAssets:
    """What `serve_app_through_harness` served (URLs) and failed to fetch."""

    def __init__(self) -> None:
        self.served: list[str] = []
        self.errors: list[str] = []


# The files of a build under this path carry a hash of their content in the name, so one URL is one content
# (https://svelte.dev/docs/kit/project-structure, `_app/immutable`). Each is read from the server once per
# process and answered from memory after that: a page loads about 110 of them, and the HTTP round trip of each
# was a quarter of the CPU time of a page load.
_IMMUTABLE = '/_app/immutable/'
_immutable_files: dict[str, dict[str, Any]] = {}


# Both are how Node reports `vite preview` closing an idle keep-alive socket.
_RETRYABLE = ('ECONNRESET', 'socket hang up')


def fetch_app_asset(route: Any, attempts: int = 3) -> Any:
    """`route.fetch()` for one of the app's own files, retrying a connection
    reset or hang up. `vite preview` closes idle keep-alive sockets; a request that
    reuses one in that instant fails with `read ECONNRESET`, which used to be
    aborted as a failed chunk and left the page without its first element.
    Only those are retried (these are idempotent GETs); any other error, and
    one that persists, propagates."""
    for attempt in range(attempts):
        try:
            # 3xx goes to the browser as-is, so a navigation lands on the
            # URL the server actually redirected to.
            return route.fetch(max_redirects=0)
        except Exception as exc:
            if not any(k in str(exc) for k in _RETRYABLE) or attempt == attempts - 1:
                raise
    raise AssertionError('unreachable')  # pragma: no cover


def _answer(route: Any) -> dict[str, Any]:
    """The arguments of `route.fulfill()` for one of the app's own files."""
    url = route.request.url
    if url in _immutable_files:
        return _immutable_files[url]
    response = fetch_app_asset(route)
    if _IMMUTABLE not in url or response.status != 200:
        return {'response': response}
    # `body()` is decoded and has another length than the encoded one, so those two headers are not passed on.
    headers = {
        k: v
        for k, v in response.headers.items()
        if k not in {'content-encoding', 'content-length', 'transfer-encoding'}
    }
    _immutable_files[url] = {'status': 200, 'headers': headers, 'body': response.body()}
    return _immutable_files[url]


def serve_app_through_harness(page: Any, app_url: str) -> AppAssets:
    """Answer every request for the app's own origin (HTML, JS chunks,
    CSS, static files) with `route.fetch()` + `route.fulfill()` instead of
    letting Chromium's network stack load it.

    Why: Chromium aborts every request still queued for a socket with
    `net::ERR_NETWORK_CHANGED` whenever the host's network configuration
    changes — including a docker container starting or stopping on this
    machine (its host-side veth gaining/losing an IPv6 address). The SPA
    boots by loading ~60 module chunks over 6 connections per origin, so a
    container event in that ~100 ms window fails a chunk import, SvelteKit
    renders "500 Internal Error", and the test times out on its first
    element. Reproduced deterministically by starting a short-lived
    container while requests are queued; see the CHANGELOG entry.
    `route.fetch()` runs in Playwright's own HTTP client, so a fulfilled
    route never touches Chromium's socket pool. The `{api_prefix}` stub,
    registered after this, still answers the API (later routes win).
    A content-hashed file is fetched once per process (`_answer`).

    A fetch error (a down preview server, say) is recorded and the route
    aborted rather than left hanging.
    """
    assets = AppAssets()

    def handler(route: Any) -> None:
        try:
            answer = _answer(route)
            # Recorded before fulfilling: the browser's `requestfinished`
            # can be dispatched while `fulfill` is still waiting.
            assets.served.append(route.request.url)
            route.fulfill(**answer)
        except Exception as exc:
            assets.errors.append(f'{route.request.method} {route.request.url}: {exc!r}')
            with contextlib.suppress(Exception):
                route.abort('failed')

    page.route(f'{app_url.rstrip("/")}/**', handler)
    return assets

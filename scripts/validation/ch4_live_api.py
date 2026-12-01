"""A small HTTP client for the chapter 4 gate scripts: JSON in and out, bounded, with the login.

`base_url` is the API (`http://127.0.0.1:4703`) or a Cropwright origin that proxies it; the login of
a Cropwright behind basic auth comes from `OP_CROPWRIGHT_LIVE_USER` and
`OP_CROPWRIGHT_LIVE_PASSWORD_FILE` (read by `frontend/e2e/fixtures/live_auth.py`, the one reader; the
password is never an argument or a variable). Every call has a timeout; an HTTP error carries the
served body so a script can print the sentence the product gave.
"""

from __future__ import annotations

import importlib.util
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final


ROOT: Final = Path(__file__).resolve().parents[2]
TIMEOUT_S: Final = 30
EVENT_FRAME_PREFIX: Final = b'data:'
_AUTH_MODULE: Final = ROOT / 'frontend' / 'e2e' / 'fixtures' / 'live_auth.py'


class ApiError(Exception):
    """A non-2xx answer or an unreachable server; `status` is 0 when nothing answered."""

    def __init__(self, status: int, method: str, url: str, body: str) -> None:
        super().__init__(f'{method} {url} -> {status}: {body[:300]}')
        self.status = status
        self.body = body


def _auth_headers(environ: dict[str, str] | None) -> dict[str, str]:
    spec = importlib.util.spec_from_file_location('live_auth', _AUTH_MODULE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        return module.auth_headers(environ)  # type: ignore[no-any-return]
    except module.LiveAuthError as exc:
        raise ApiError(0, 'login', '-', str(exc)) from exc


class LiveApi:
    """GET, POST and DELETE of JSON, and a bounded wait for the next event of a project."""

    def __init__(
        self,
        base_url: str,
        environ: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        if not base_url.startswith(('http://', 'https://')):
            raise ApiError(
                0, 'init', base_url, 'the API address must start with http:// or https://'
            )
        self.base_url = base_url.rstrip('/')
        self._headers = {**_auth_headers(environ), **(headers or {})}

    def request(
        self, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None
    ) -> Any:
        data = None if body is None else json.dumps(body).encode()
        merged = {**self._headers, **(headers or {})}
        if data is not None:
            merged['Content-Type'] = 'application/json'
        req = urllib.request.Request(  # the operator's own deployment
            f'{self.base_url}{path}', data=data, method=method, headers=merged
        )
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as response:  # nosec B310  scheme checked in __init__
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise ApiError(exc.code, method, path, exc.read().decode(errors='replace')) from exc
        except OSError as exc:
            raise ApiError(0, method, path, str(exc)) from exc
        return json.loads(raw) if raw else None

    def get_raw(self, path: str) -> tuple[int, bytes]:
        """A GET whose answer is not JSON (a page, a script): the status and the body. An unreachable
        server answers `(0, b'')`."""
        req = urllib.request.Request(f'{self.base_url}{path}', headers=self._headers)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as response:  # nosec B310  scheme checked in __init__
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except OSError:
            return 0, b''

    def get(self, path: str) -> Any:
        return self.request('GET', path)

    def post(self, path: str, body: Any = None, headers: dict[str, str] | None = None) -> Any:
        return self.request('POST', path, {} if body is None else body, headers)

    def status_of(self, path: str) -> int:
        """The HTTP status of a GET, whatever it is (0 when nothing answered)."""
        try:
            self.request('GET', path)
        except ApiError as exc:
            return exc.status
        return 200

    def wait_event(self, events_path: str, wait_s: float) -> bool:
        """Block until the project's event stream sends a frame, or `wait_s` passes. True when a
        frame came. The stream only wakes the caller; what happened is read from the run itself."""
        req = urllib.request.Request(  # the operator's own deployment
            f'{self.base_url}{events_path}',
            headers={**self._headers, 'Accept': 'text/event-stream'},
        )
        deadline = time.monotonic() + wait_s
        try:
            with urllib.request.urlopen(req, timeout=wait_s) as stream:  # nosec B310  scheme checked in __init__
                for line in stream:
                    if line.startswith(EVENT_FRAME_PREFIX):
                        return True
                    if time.monotonic() > deadline:  # heartbeats keep the socket busy
                        return False
        except OSError:
            return False  # the wait ran out, or the stream dropped: the caller reads the run again
        return False

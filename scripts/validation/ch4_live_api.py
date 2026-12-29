"""A small HTTP client for the chapter 4 gate scripts: JSON in and out, bounded, with the login.

`base_url` is the API (`http://127.0.0.1:4703`) or a Cropwright origin that proxies it. The person's key
travels in `headers` (`scripts/lib/api_auth.py` makes it); a client made without headers sends none. Every
call has a timeout; an HTTP error carries the served body so a script can print the sentence the product
gave.
"""

from __future__ import annotations

import importlib.util
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final


def _load_busy_reads() -> Any:
    """``frontend/e2e/fixtures/busy_reads.py``, the one wait for a busy server, loaded by path."""
    path = Path(__file__).resolve().parents[2] / 'frontend' / 'e2e' / 'fixtures' / 'busy_reads.py'
    spec = importlib.util.spec_from_file_location('busy_reads', path)
    if spec is None or spec.loader is None:
        msg = f'cannot load {path}'
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_busy_reads: Final = _load_busy_reads()
TIMEOUT_S: Final = 30
EVENT_RETRY_GAP_S: Final = 2.0
EVENT_FRAME_PREFIX: Final = b'data:'


class ApiError(Exception):
    """A non-2xx answer or an unreachable server; `status` is 0 when nothing answered."""

    def __init__(self, status: int, method: str, url: str, body: str) -> None:
        super().__init__(f'{method} {url} -> {status}: {body[:300]}')
        self.status = status
        self.body = body


class LiveApi:
    """GET, POST and DELETE of JSON, and a bounded wait for the next event of a project."""

    def __init__(self, base_url: str, headers: dict[str, str] | None = None) -> None:
        if not base_url.startswith(('http://', 'https://')):
            raise ApiError(
                0, 'init', base_url, 'the API address must start with http:// or https://'
            )
        self.base_url = base_url.rstrip('/')
        self._headers = dict(headers or {})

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
        server answers `(0, b'')`; a busy one (503 with `Retry-After`) is asked again first."""
        req = urllib.request.Request(f'{self.base_url}{path}', headers=self._headers)
        try:
            with _busy_reads.urlopen_waiting(req, timeout=TIMEOUT_S) as response:  # nosec B310  scheme checked in __init__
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
        frame came. The stream only wakes the caller; what happened is read from the run itself.

        A stream that is refused, drops or closes without a frame returns at once, and a caller that
        reads again on every return would then spin. So without a frame this returns no sooner than
        `EVENT_RETRY_GAP_S` after the call (or `wait_s`, if that is less): one bounded sleep."""
        req = urllib.request.Request(  # the operator's own deployment
            f'{self.base_url}{events_path}',
            headers={**self._headers, 'Accept': 'text/event-stream'},
        )
        started = time.monotonic()
        deadline = started + wait_s
        try:
            with urllib.request.urlopen(req, timeout=wait_s) as stream:  # nosec B310  scheme checked in __init__
                for line in stream:
                    if line.startswith(EVENT_FRAME_PREFIX):
                        return True
                    if time.monotonic() > deadline:  # heartbeats keep the socket busy
                        break
        except OSError:
            pass  # the wait ran out, or the stream dropped: the caller reads the run again
        time.sleep(max(0.0, min(started + EVENT_RETRY_GAP_S, deadline) - time.monotonic()))
        return False

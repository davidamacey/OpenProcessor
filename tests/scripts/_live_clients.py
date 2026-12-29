"""The clients of the live tiers, loaded by path, and a fake server for them: each request takes the next
answer of a script (the last one stays), so a test says "refused once, then answered"."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

REPO = Path(__file__).resolve().parents[2]
E2E = REPO / 'frontend' / 'e2e'
PROJECT = {'slug': 'p', 'prefix': '/curation/projects/p'}
sys.path.append(str(E2E))
sys.path.append(str(REPO / 'phone' / 'e2e'))


def load(name: str, path: Path) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


live = load('live_conftest_offline', E2E / 'live' / 'conftest.py')
ui = load('ui_acceptance_api_offline', E2E / 'live' / 'ui_acceptance_api.py')
phone = load('phone_server_offline', REPO / 'phone' / 'e2e' / 'server.py')


@dataclass
class Answer:
    status: int
    body: Any = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)


@contextmanager
def serve(*answers: Answer) -> Iterator[tuple[str, list[str]]]:
    """``(base url, the "METHOD path" of every request)``."""
    script = list(answers)
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def _answer(self) -> None:
            self.rfile.read(int(self.headers.get('Content-Length') or 0))
            seen.append(f'{self.command} {self.path}')
            answer = script.pop(0) if len(script) > 1 else script[0]
            body = json.dumps(answer.body).encode()
            self.send_response(answer.status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            for name, value in answer.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

    for verb in ('do_GET', 'do_POST', 'do_DELETE'):  # the handler's own method names
        setattr(Handler, verb, Handler._answer)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def phone_client(url: str) -> Any:
    """The phone gates' signed-in person, without the account file and the server's certificate."""
    client = phone.Server.__new__(phone.Server)
    client.base, client._cookie, client._tls = url, None, None
    return client


class Response:
    """Playwright's ``APIResponse``: ``headers`` are lower-cased."""

    def __init__(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
        self.status, self.headers, self._body = status, headers or {}, body

    def json(self) -> Any:
        return self._body

    def text(self) -> str:
        return str(self._body)


class Api:
    """Playwright's ``APIRequestContext.get``."""

    def __init__(self, *answers: Response) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []

    def get(self, url: str) -> Response:
        self.asked.append(url)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

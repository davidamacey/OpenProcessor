"""Fixtures of the audit tooling's tests."""

from __future__ import annotations

import functools
import http.server
import threading

import pytest
from audit_support import CLEAN


@pytest.fixture
def fixture_site(tmp_path):
    """A tiny static server whose `/` is the clean page; stopped at teardown."""
    (tmp_path / 'site').mkdir()
    (tmp_path / 'site' / 'index.html').write_text(CLEAN)
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(tmp_path / 'site')
    )
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown()
    thread.join(timeout=5)

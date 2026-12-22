"""The installer's API probe: GET /ready through the front, with the standard library only.

It runs inside the api-py container, whose runtime image has no OpenCV or NumPy (they are in
requirements-ml.txt), and the inference routes need an API key the installer does not hold.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

# The real GET /ready shapes (src/routers/health.py readiness_payload).
READY = {
    'status': 'ready',
    'version': '0.7.0',
    'api_version': 'v1',
    'services': {
        'database': {'ok': True, 'detail': 'ok'},
        'frame_engine': {'ok': True, 'detail': 'ready'},
        'faces': {'enabled': True},
    },
}
NOT_READY = {
    'status': 'not_ready',
    'services': {
        'database': {'ok': True},
        'frame_engine': {'ok': False, 'detail': 'unreachable'},
        'models': {'ok': False, 'not_ready': []},
        'faces': {'enabled': True},
    },
}


def _probe_source() -> str:
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    m = re.search(r"_API_PROBE_PY='\n(.*?)\n'\n", text, re.S)
    assert m, '_API_PROBE_PY not found'
    return m.group(1)


def _run_probe(
    body: dict, code: int = 200, seen: list[str] | None = None
) -> subprocess.CompletedProcess:
    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if seen is not None:
                seen.append(self.path)
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a: object) -> None:
            pass

    srv = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    wrapper = (
        "import sys; sys.modules['cv2'] = None; sys.modules['numpy'] = None; "
        f'src = {_probe_source()!r}; sys.argv = ["probe", sys.argv[1]]; exec(src)'
    )
    try:
        return subprocess.run(
            [sys.executable, '-c', wrapper, f'http://127.0.0.1:{srv.server_port}'],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        srv.shutdown()


def test_probe_passes_on_real_ok_health_shape() -> None:
    r = _run_probe(READY)
    assert r.returncode == 0, r.stdout + r.stderr


def test_probe_asks_only_the_public_ready_route() -> None:
    """`/curation/health` answers 401 until someone signs in; the inference routes need a key."""
    seen: list[str] = []
    assert _run_probe(READY, seen=seen).returncode == 0
    assert seen == ['/ready']


def test_probe_fails_on_a_503_and_names_the_services_that_are_down() -> None:
    r = _run_probe(NOT_READY, code=503)
    assert r.returncode == 1
    assert 'HTTP 503' in r.stdout
    assert 'frame_engine' in r.stdout
    assert 'models' in r.stdout
    assert 'database' not in r.stdout


def test_probe_does_not_import_the_image_libraries() -> None:
    source = _probe_source()
    assert 'cv2' not in source
    assert 'numpy' not in source


def test_health_waits_for_the_vlm_before_the_functional_probe() -> None:
    """A cold VLM load takes minutes; the verdict comes after it."""
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    body = text[text.index('run_health() {') :]
    body = body[: body.index('\n}\n')]
    assert body.index('VLM_PORT') < body.index('_API_PROBE_PY')


def test_health_probes_through_the_front_not_a_hardcoded_port() -> None:
    """api-py listens on 4613; users reach the Rust front `api` on 8000."""
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    assert '127.0.0.1:8000' not in _probe_source()
    body = text[text.index('run_health() {') :]
    body = body[: body.index('\n}\n')]
    assert '"$_API_PROBE_PY" "http://api:8000"' in body

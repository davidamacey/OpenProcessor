"""The installer's functional API probe against the real response shapes."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]

# Real GET /curation/health shape (src/routers/curation/global_status.py).
HEALTH_OK = {
    'status': 'ok',
    'triton': {'reachable': True, 'detail': ''},
    'opensearch': {'reachable': True},
    'vlm': {'reachable': True, 'model': 'local-vlm'},
    'mlflow_public_url': 'http://localhost:4609',
    'version': '0.4.1',
    'api_version': 'v1',
}
HEALTH_DEGRADED_NO_VLM = {**HEALTH_OK, 'status': 'degraded', 'vlm': {'reachable': False}}


def _probe_source() -> str:
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    m = re.search(r"_API_PROBE_PY='\n(.*?)\n'\n", text, re.S)
    assert m, '_API_PROBE_PY not found'
    return m.group(1)


def _run_probe(
    health: dict,
    curation: str = '1',
    vlm: str = '1',
    faces: str = '1',
    posted: list[str] | None = None,
    widths: dict[str, int] | None = None,
) -> subprocess.CompletedProcess:
    class H(BaseHTTPRequestHandler):
        def _send(self, body: dict) -> None:
            raw = json.dumps(body).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._send(health)

        def do_POST(self) -> None:
            if posted is not None:
                posted.append(self.path)
            self.rfile.read(int(self.headers.get('Content-Length', 0)))
            w = {'/embed/image': 1024, '/embed/text': 1024, **(widths or {})}
            self._send({'embedding': [0.0] * w.get(self.path, 1024)})

        def log_message(self, *a: object) -> None:
            pass

    srv = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        return subprocess.run(
            [
                sys.executable,
                '-c',
                _probe_source(),
                curation,
                vlm,
                faces,
                f'http://127.0.0.1:{srv.server_port}',
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        srv.shutdown()


pytest.importorskip('cv2')


def test_probe_passes_on_real_ok_health_shape() -> None:
    r = _run_probe(HEALTH_OK)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'registry' not in r.stdout


def test_probe_calls_the_face_route_only_when_faces_are_on() -> None:
    on: list[str] = []
    off: list[str] = []
    assert _run_probe(HEALTH_OK, faces='1', posted=on).returncode == 0
    assert _run_probe(HEALTH_OK, faces='0', posted=off).returncode == 0
    assert '/faces/detect' in on
    assert '/faces/detect' not in off
    assert '/detect' in off


def test_probe_degraded_without_vlm_fails_cleanly_not_keyerror() -> None:
    r = _run_probe(HEALTH_DEGRADED_NO_VLM)
    assert r.returncode == 1
    assert "'registry'" not in r.stdout + r.stderr


def test_health_waits_for_the_vlm_before_the_functional_probe() -> None:
    """A cold VLM load takes minutes and the probe requires it reachable."""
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
    assert '"$_API_PROBE_PY" "$cur" "$vlm_on" "$faces_on" "http://api:8000"' in body


def test_probe_accepts_the_served_width_not_a_fixed_512() -> None:
    assert _run_probe(HEALTH_OK, widths={'/embed/image': 1024, '/embed/text': 1024}).returncode == 0
    assert _run_probe(HEALTH_OK, widths={'/embed/image': 512, '/embed/text': 512}).returncode == 0


def test_probe_fails_when_text_and_image_widths_differ() -> None:
    r = _run_probe(HEALTH_OK, widths={'/embed/image': 1024, '/embed/text': 512})
    assert r.returncode == 1
    assert '/embed/text' in r.stdout + r.stderr

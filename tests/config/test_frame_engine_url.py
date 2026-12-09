"""The engine's address is read from ``src.config`` so a trainer or a bake-off, which carry no web code,
can address it (``src.clients.frame_engine`` reaches ``src.core``)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_the_address_is_read_without_loading_the_web_stack() -> None:
    probe = (
        'import sys\n'
        'from src.config.frame_engine import frame_engine_url\n'
        'print(frame_engine_url())\n'
        "print(sorted(m for m in sys.modules if m.startswith(('src.core', 'src.clients.frame_engine'))))\n"
    )
    env = {'PYTHONPATH': str(ROOT), 'OP_FRAME_ENGINE_URL': 'fe:8001'}
    out = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
        env=env,
        cwd=ROOT,
    )
    assert out.stdout.split('\n')[:2] == ['fe:8001', '[]']

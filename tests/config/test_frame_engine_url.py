"""The engine's address is read from ``src.config`` so a trainer or a bake-off, which carry no web code,
can address it (``src.clients.frame_engine`` reaches ``src.core``)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from clients._model_repo import write_model


ROOT = Path(__file__).resolve().parents[2]


def test_the_resolver_names_the_engine_without_loading_the_web_stack(tmp_path: Path) -> None:
    write_model(tmp_path, 'cars_det', 'yolo11')
    probe = (
        'import sys\n'
        'from src.clients.model_server import engine_url_for\n'
        "print(engine_url_for('cars_det'))\n"
        "print(sorted(m for m in sys.modules if m.startswith(('src.core', 'src.clients.frame_engine'))))\n"
    )
    env = {
        'PYTHONPATH': str(ROOT),
        'OP_TRITON_MODEL_REPO': str(tmp_path),
        'OP_FRAME_ENGINE_NATIVE_FAMILIES': 'yolo',
        'OP_FRAME_ENGINE_URL': 'fe:8001',
    }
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

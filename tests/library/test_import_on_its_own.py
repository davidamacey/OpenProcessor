"""A service module imports on its own: an import cycle shows only when the module on it is the first one in."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    'module',
    [
        'src.services.library.search_collections',
        'src.services.library.event_lists',
        'src.services.library.event_standout',
    ],
)
def test_the_module_imports_first(module: str) -> None:
    done = subprocess.run(
        [sys.executable, '-c', f'import {module}'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]

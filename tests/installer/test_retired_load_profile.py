"""The deploy CLI and the installer refuse a ``.env`` that still sets ``OP_LOAD_PROFILE``.

It is read by nothing now: a value left in ``.env`` would look like a working ingest profile and do
nothing (scripts/lib/retired_env.sh). The API refuses it too (src/config/retired_env.py).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _refuse(env_file: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            'bash',
            '-c',
            'source scripts/lib/retired_env.sh; refuse_retired_env "$1"',
            'x',
            str(env_file),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


@pytest.mark.parametrize(
    'line', ['OP_LOAD_PROFILE=ingest', 'OP_LOAD_PROFILE=full', 'OP_LOAD_PROFILE=']
)
def test_a_set_load_profile_is_refused_naming_both_new_settings(tmp_path: Path, line: str) -> None:
    env = tmp_path / '.env'
    env.write_text(f'OP_FACES_ENABLED=true\n{line}\n')
    done = _refuse(env)
    assert done.returncode == 2
    assert 'OP_LOAD_PROFILE was removed' in done.stderr
    assert 'OP_TRITON_PRELOAD' in done.stderr
    assert 'OP_TRITON_ON_DEMAND' in done.stderr


def test_a_commented_out_load_profile_is_not_refused(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text('# OP_LOAD_PROFILE=ingest\nOP_TRITON_ON_DEMAND=true\n')
    assert _refuse(env).returncode == 0

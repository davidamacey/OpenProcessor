"""``openprocessor test full|visual`` runs the files that exist, and `full` names a missing setting."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


def _cmd_test(proj: Path, kind: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    script = (
        f'PROJECT_DIR="{proj}"; SCRIPT_DIR="{REPO_ROOT}/scripts"; API_PORT=4603; '
        'source "$SCRIPT_DIR/lib/colors.sh"; source "$SCRIPT_DIR/lib/cli_dev.sh"; '
        f'cmd_test {kind}'
    )
    return subprocess.run(
        ['bash', '-c', script],
        capture_output=True,
        text=True,
        check=False,
        env={'PATH': '/usr/bin:/bin', **env},
    )


def _project(tmp_path: Path) -> Path:
    py = tmp_path / '.venv' / 'bin' / 'python'
    py.parent.mkdir(parents=True)
    py.write_text('#!/bin/sh\necho "RAN $@"\n')
    py.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize('missing', ['OP_API', 'OP_API_KEY', 'OP_TEST_FACE_IMAGES'])
def test_full_fails_naming_the_unset_variable(tmp_path: Path, missing: str) -> None:
    env = {k: 'x' for k in ('OP_API', 'OP_API_KEY', 'OP_TEST_FACE_IMAGES') if k != missing}
    result = _cmd_test(_project(tmp_path), 'full', env)
    assert result.returncode != 0
    assert f'{missing} is not set' in result.stdout + result.stderr


def test_full_runs_the_gpu_route_tests(tmp_path: Path) -> None:
    env = dict.fromkeys(('OP_API', 'OP_API_KEY', 'OP_TEST_FACE_IMAGES'), 'x')
    result = _cmd_test(_project(tmp_path), 'full', env)
    assert result.returncode == 0
    assert 'tests/gpu/test_gpu_core_routes.py' in result.stdout
    assert '-m gpu' in result.stdout


def test_visual_runs_the_moved_renderer(tmp_path: Path) -> None:
    result = _cmd_test(_project(tmp_path), 'visual', {})
    assert result.returncode == 0
    assert 'scripts/validation/render_visual_results.py' in result.stdout

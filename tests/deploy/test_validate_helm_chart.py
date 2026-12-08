"""The chart hook fails closed: a missing tool is an error, never a skipped check."""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

from deploy._helm import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


SCRIPT = REPO_ROOT / 'scripts' / 'deploy' / 'validate_helm_chart.sh'


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a copy of the script in a bare tree: no `.venv/bin`, and a PATH with neither helm nor kubeconform."""
    copy = tmp_path / 'scripts' / 'deploy' / SCRIPT.name
    copy.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, copy)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for tool in ('dirname', 'mkdir', 'sed'):
        (bin_dir / tool).symlink_to(shutil.which(tool) or tool)
    return subprocess.run(
        ['/bin/bash', str(copy), *args],
        capture_output=True,
        text=True,
        env={'PATH': str(bin_dir)},
        timeout=60,
        check=False,
    )


def test_a_missing_tool_fails_the_hook(tmp_path: Path) -> None:
    result = _run(tmp_path)
    assert result.returncode == 1
    assert 'is not installed' in result.stderr


def test_an_unknown_option_is_a_usage_error(tmp_path: Path) -> None:
    result = _run(tmp_path, '--nope')
    assert result.returncode == 2
    assert 'unknown option' in result.stderr

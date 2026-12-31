"""check_storage.py: a script may not write to a fixed temp folder or leave a volume behind."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_storage as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo


@pytest.mark.parametrize(
    ('path', 'line', 'kind'),
    [
        ('scripts/a.sh', 'out=/tmp/result.txt', 'tmp-path'),
        ('scripts/a.py', "OUT = '/tmp/result'", 'tmp-path'),
        ('docker-compose.yml', '      - /tmp/data:/data', 'tmp-path'),
        ('docker-compose.yml', '      - ${OP_DATA:-/srv/data}:/data', 'data-fallback'),
        ('scripts/a.sh', 'docker rm -f "$name"', 'rm-keeps-volumes'),
        ('pyproject.toml', '[tool.pytest.ini_options]', 'pytest-retention'),
    ],
)
def test_each_kind_is_found_and_fails(
    scratch_repo: ScratchRepo,
    baseline_file: Callable[[str], Path],
    path: str,
    line: str,
    kind: str,
) -> None:
    scratch_repo.write(path, f'{line}\n')
    found, broken = guard.scan(scratch_repo.root)
    assert not broken
    assert found[f'{path}::{kind}'] == 1
    baseline = str(baseline_file(''))
    assert guard.main(['--root', str(scratch_repo.root), '--baseline', baseline]) == 1


@pytest.mark.parametrize(
    'line',
    [
        'out=$(mktemp -d "${TMPDIR:-/tmp}/run.XXXXXX")',
        '# writes /tmp/result.txt',
        'docker rm -fv "$name"',
        'out=/tmp/x # storage-ok: inside the container',
        'work=$repo/.claude/tmp/run',
    ],
)
def test_a_temp_folder_of_the_run_and_a_stated_reason_pass(
    scratch_repo: ScratchRepo, line: str
) -> None:
    scratch_repo.write('scripts/a.sh', f'{line}\n')
    assert guard.scan(scratch_repo.root) == ({}, [])

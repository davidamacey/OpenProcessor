"""``scripts/dev/check_cargo_targets.py`` reports Rust build output that is in the wrong place."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'dev' / 'check_cargo_targets.py'
GIT_ENV = {
    'GIT_CONFIG_GLOBAL': os.devnull,
    'GIT_CONFIG_NOSYSTEM': '1',
    'GIT_AUTHOR_NAME': 't',
    'GIT_AUTHOR_EMAIL': 't@example.invalid',
    'GIT_COMMITTER_NAME': 't',
    'GIT_COMMITTER_EMAIL': 't@example.invalid',
}


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_ENV)
    return env


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ['git', '-C', str(repo), *args], check=True, capture_output=True, env=_env()
    )  # fixed argv


def _check(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # fixed argument list, no shell
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, timeout=30, check=False, env=_env(),
    )  # fmt: skip


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    main = tmp_path / 'main-checkout'
    main.mkdir()
    _git(main, 'init', '-q', '-b', 'main')
    _git(main, 'commit', '-q', '--allow-empty', '-m', 'first')
    for lane in ('lane-a', 'lane-b'):
        _git(main, 'worktree', 'add', '-q', '-b', lane, str(tmp_path / lane))
    return main


def test_clean_state_passes(repo: Path, tmp_path: Path) -> None:
    scratch = tmp_path / 'scratch'
    (scratch / 'lane-a').mkdir(parents=True)
    (scratch / 'lane-b').mkdir()
    (scratch / 'main-checkout').mkdir()
    (scratch / 'gc.log').write_text('not a folder', encoding='utf-8')
    done = _check('--repo', str(repo), '--scratch', str(scratch))
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout == ''


def test_an_orphan_scratch_folder_and_a_native_target_in_git_fail(
    repo: Path, tmp_path: Path
) -> None:
    scratch = tmp_path / 'scratch'
    (scratch / 'lane-a').mkdir(parents=True)
    (scratch / 'gone-lane').mkdir()
    (repo / '.git' / 'native-target').mkdir()
    done = _check('--repo', str(repo), '--scratch', str(scratch))
    assert done.returncode == 1
    assert sorted(done.stdout.splitlines()) == sorted(
        [
            f'{repo / ".git" / "native-target"}: build output inside .git',
            f'{scratch / "gone-lane"}: no worktree of this repository has this folder name',
        ]
    )
    (scratch / 'gone-lane').rmdir()
    (repo / '.git' / 'native-target').rmdir()
    assert _check('--repo', str(repo), '--scratch', str(scratch)).returncode == 0


def test_a_named_folder_is_ignored(repo: Path, tmp_path: Path) -> None:
    scratch = tmp_path / 'scratch'
    (scratch / 'sccache').mkdir(parents=True)
    assert _check('--repo', str(repo), '--scratch', str(scratch)).returncode == 1
    done = _check('--repo', str(repo), '--scratch', str(scratch), '--ignore', 'sccache')
    assert done.returncode == 0, done.stdout


def test_an_idle_native_target_is_a_warning_and_fails_only_when_strict(
    repo: Path, tmp_path: Path
) -> None:
    target = tmp_path / 'lane-a' / 'native' / 'target'
    target.mkdir(parents=True)
    old = target.stat().st_mtime - 10 * 86400
    os.utime(target, (old, old))
    done = _check('--repo', str(repo), '--max-idle-days', '3')
    assert done.returncode == 0
    assert 'warning' in done.stdout
    assert str(target) in done.stdout
    assert _check('--repo', str(repo), '--max-idle-days', '3', '--strict').returncode == 1


def test_without_a_scratch_setting_only_the_git_check_runs(repo: Path) -> None:
    done = _check('--repo', str(repo))
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_path_that_is_not_a_repository_is_a_usage_error(tmp_path: Path) -> None:
    done = _check('--repo', str(tmp_path / 'nowhere'))
    assert done.returncode == 2
    assert done.stdout == ''


def test_help_says_what_it_checks() -> None:
    done = _check('--help')
    assert done.returncode == 0
    assert 'native-target' in done.stdout

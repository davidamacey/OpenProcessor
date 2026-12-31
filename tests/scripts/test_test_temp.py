"""Temporary files of a test run go to the repository's disk (scripts/dev/test_temp.py)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
PROBE = """
import sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import test_temp
print(test_temp.use_the_repository_disk(Path(sys.argv[2])))
print(tempfile.gettempdir())
"""


def _checkouts(tmp_path: Path, *, temp: bool = True) -> tuple[Path, Path]:
    main, tree = tmp_path / 'main', tmp_path / 'main' / '.claude' / 'worktrees' / 'lane'
    (main / '.git' / 'worktrees' / 'lane').mkdir(parents=True)
    tree.mkdir(parents=True)
    (tree / '.git').write_text(f'gitdir: {main}/.git/worktrees/lane\n')
    if temp:
        (main / '.claude' / 'tmp').mkdir()
    return main, tree


def _probe(repo: Path, **env: str) -> list[str]:
    base = {k: v for k, v in os.environ.items() if k not in ('TMPDIR', 'PYTEST_DEBUG_TEMPROOT')}
    done = subprocess.run(
        [sys.executable, '-c', PROBE, str(REPO / 'scripts' / 'dev'), str(repo)],
        env={**base, **env}, capture_output=True, text=True, check=True, timeout=60,
    )  # fmt: skip
    return done.stdout.splitlines()


def test_a_worktree_and_the_main_checkout_share_one_folder(tmp_path: Path) -> None:
    main, tree = _checkouts(tmp_path)
    folder = str(main / '.claude' / 'tmp' / 't')
    assert _probe(tree) == [folder, folder]
    assert _probe(main) == [folder, folder]


@pytest.mark.parametrize('name', ['TMPDIR', 'PYTEST_DEBUG_TEMPROOT'])
def test_a_folder_the_caller_chose_stays(tmp_path: Path, name: str) -> None:
    _, tree = _checkouts(tmp_path)
    mine = tmp_path / 'mine'
    mine.mkdir()
    chosen, used = _probe(tree, **{name: str(mine)})
    assert chosen == 'None'
    assert not used.startswith(str(tmp_path / 'main'))


def test_a_checkout_without_the_folder_keeps_the_systems(tmp_path: Path) -> None:
    _, tree = _checkouts(tmp_path, temp=False)
    assert _probe(tree)[0] == 'None'


def test_git_does_not_take_a_test_folder_for_a_part_of_this_repository(tmp_path: Path) -> None:
    done = subprocess.run(
        ['git', 'rev-parse', '--show-toplevel'], cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 128, done.stdout


def test_pytest_and_tempfile_write_to_one_place(tmp_path: Path) -> None:
    assert tmp_path.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())

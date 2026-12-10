"""paths: the private output folder must be named artifacts_local AND ignored by git where a checkout holds it."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from scripts.research.bench3 import paths


if TYPE_CHECKING:
    from pathlib import Path


def _repo(root: Path, ignore: str | None) -> Path:
    root.mkdir()
    subprocess.run(['git', '-C', str(root), 'init', '-q'], check=True)
    if ignore is not None:
        (root / '.gitignore').write_text(ignore)
    return root


def test_a_folder_outside_any_checkout_is_accepted(tmp_path: Path) -> None:
    assert (
        paths.require_private_dir(tmp_path / 'artifacts_local' / 'x')
        == (tmp_path / 'artifacts_local' / 'x').resolve()
    )


def test_an_artifacts_local_folder_git_does_not_ignore_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path / 'repo', ignore=None)
    with pytest.raises(paths.NotPrivatePathError, match='not git-ignored'):
        paths.require_private_dir(repo / 'artifacts_local' / 'bench3')


def test_an_ignored_artifacts_local_folder_is_accepted(tmp_path: Path) -> None:
    repo = _repo(tmp_path / 'repo', ignore='artifacts_local/\n')
    assert paths.require_private_dir(repo / 'artifacts_local' / 'bench3').name == 'bench3'


def test_the_name_alone_is_still_required(tmp_path: Path) -> None:
    repo = _repo(tmp_path / 'repo', ignore='docs/\n')
    with pytest.raises(paths.NotPrivatePathError, match='artifacts_local'):
        paths.require_private_dir(repo / 'docs')

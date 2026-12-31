"""Where the tests write temporary files: the main checkout's ``.claude/tmp/t``, on the disk of the repository.

``/tmp`` is on the system disk of a development host and nothing empties it; a run leaves gigabytes there. Both suites load
this file by path (``tests/conftest.py`` and ``frontend/e2e/conftest.py`` have a virtual environment each) before anything
asks for a temporary folder. A folder the caller chose stays (``TMPDIR``, ``PYTEST_DEBUG_TEMPROOT``: a round sets both), and
so does the system's in a checkout without ``.claude/tmp``, a CI runner's."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def main_checkout(repo: Path) -> Path:
    """The checkout a worktree belongs to: its ``.git`` is a file that names ``<main>/.git/worktrees/<name>``
    (https://git-scm.com/docs/gitrepository-layout, "gitdir")."""
    git = repo / '.git'
    if not git.is_file():
        return repo
    target = Path(git.read_text().removeprefix('gitdir:').strip())
    if target.parent.name != 'worktrees':
        return repo
    return (repo / target).resolve().parents[2]


def use_the_repository_disk(repo: Path) -> Path | None:
    """Point ``tempfile``, pytest and every child process at the folder; ``None`` when this run keeps its own."""
    parent = main_checkout(repo) / '.claude' / 'tmp'
    if 'TMPDIR' in os.environ or 'PYTEST_DEBUG_TEMPROOT' in os.environ or not parent.is_dir():
        root = None
    else:
        root = parent / 't'
        root.mkdir(exist_ok=True)
        os.environ['TMPDIR'] = os.environ['PYTEST_DEBUG_TEMPROOT'] = str(root)
        tempfile.tempdir = None  # read again: it is kept from the first use
    # A test's folder is inside the main checkout then, and git looks for a repository in every folder above it
    # (https://git-scm.com/docs/git#Documentation/git.txt-GITCEILINGDIRECTORIES).
    os.environ['GIT_CEILING_DIRECTORIES'] = os.path.realpath(tempfile.gettempdir())
    return root

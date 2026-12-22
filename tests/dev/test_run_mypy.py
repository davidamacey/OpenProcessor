"""The mypy hook starts a cold worktree from a sibling's cache, and never from one a running mypy is writing."""

from __future__ import annotations

import os
import sqlite3
from typing import TYPE_CHECKING

import pytest

from scripts.dev import run_mypy


if TYPE_CHECKING:
    from pathlib import Path


def _cache(tree: Path, content: str, mtime: int, *extra: str) -> Path:
    folder = tree / run_mypy.CACHE
    folder.mkdir(parents=True)
    for name in ('cache.0.db', *extra):
        (folder / name).write_text(content)
        os.utime(folder / name, (mtime, mtime))
    return tree


@pytest.fixture
def root(tmp_path: Path) -> Path:
    tree = tmp_path / 'root'
    tree.mkdir()
    return tree


def test_a_cold_worktree_gets_a_copy_of_the_newest_cache(tmp_path: Path, root: Path) -> None:
    old = _cache(tmp_path / 'old', 'old', 100)
    new = _cache(tmp_path / 'new', 'new', 200)
    assert run_mypy.seed(root, [root, old, new, tmp_path / 'gone']) == new
    copied = root / run_mypy.CACHE / 'cache.0.db'
    assert copied.read_text() == 'new'
    # mypy compares the times of its own files, so the copy keeps them
    assert copied.stat().st_mtime == 200
    assert [p.name for p in (root / '.mypy_cache').iterdir()] == [run_mypy.CACHE.name]


def test_a_cache_in_use_is_passed_over(tmp_path: Path, root: Path) -> None:
    idle = _cache(tmp_path / 'idle', 'idle', 100)
    busy = tmp_path / 'busy'
    (busy / run_mypy.CACHE).mkdir(parents=True)
    # what a running mypy leaves beside its database: a real SQLite connection, not a name written by hand
    db = sqlite3.connect(busy / run_mypy.CACHE / 'cache.0.db')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE t (x)')
    try:
        assert run_mypy.seed(root, [busy, idle]) == idle
    finally:
        db.close()


def test_a_cache_that_changes_during_the_copy_is_thrown_away(
    tmp_path: Path, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _cache(tmp_path / 'source', 'before', 100)
    copytree = run_mypy.shutil.copytree

    def copy_while_mypy_writes(src: Path, dst: Path) -> None:
        copytree(src, dst)
        (src / 'cache.0.db').write_text('after')

    monkeypatch.setattr(run_mypy.shutil, 'copytree', copy_while_mypy_writes)
    assert run_mypy.seed(root, [source]) is None
    assert list((root / '.mypy_cache').iterdir()) == []


@pytest.mark.parametrize(
    ('own_cache', 'chosen', 'sibling', 'workers'),
    [
        (False, None, False, 'auto'),
        (False, None, True, None),
        (True, None, False, None),
        (False, 'elsewhere', False, None),
    ],
)
def test_worker_processes_only_for_a_cold_start(
    tmp_path: Path,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    own_cache: bool,
    chosen: str | None,
    sibling: bool,
    workers: str | None,
) -> None:
    if own_cache:
        _cache(root, 'own', 100)
    trees = [_cache(tmp_path / 'sibling', 'sibling', 100)] if sibling else []
    monkeypatch.setattr(run_mypy, '__file__', str(root / 'scripts' / 'dev' / 'run_mypy.py'))
    monkeypatch.setattr(run_mypy, '_worktrees', lambda _root: trees)
    monkeypatch.delenv('MYPY_NUM_WORKERS', raising=False)
    monkeypatch.delenv('MYPY_CACHE_DIR', raising=False)
    if chosen:
        monkeypatch.setenv('MYPY_CACHE_DIR', chosen)
    monkeypatch.chdir(tmp_path)
    ran: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(run_mypy.os, 'execve', lambda _exe, argv, env: ran.append((argv, env)))
    monkeypatch.setattr(run_mypy.sys, 'argv', ['run_mypy.py', 'src'])
    run_mypy.main()
    ((argv, env),) = ran
    assert env.get('MYPY_NUM_WORKERS') == workers
    assert argv[1:] == ['-m', 'mypy', 'src']
    assert (root / run_mypy.CACHE).is_dir() == (own_cache or sibling)

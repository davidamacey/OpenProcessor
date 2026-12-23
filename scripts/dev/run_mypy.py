#!/usr/bin/env python3
"""The mypy hook: mypy over the paths of ``[tool.mypy] files``, never from a cold cache when a warm one exists.

A new worktree has no ``.mypy_cache``, and a check without one takes minutes of one core; with the cache of another
worktree of the repository it takes seconds, because mypy keys an entry by the path relative to the checkout and
compares the hash of the source before it trusts it
(https://mypy.readthedocs.io/en/stable/command_line.html#incremental-mode). So a checkout with no cache starts from a
copy of the newest one among its sibling worktrees. Each worktree keeps its own afterwards: two runs never share one.

With nothing to copy (a first clone) mypy runs with worker processes
(https://mypy.readthedocs.io/en/stable/command_line.html#cmdoption-mypy-n); on a warm cache they only add start-up time.
A cache folder the caller chose (``MYPY_CACHE_DIR``) and its worker count (``MYPY_NUM_WORKERS``) are left alone.

    .venv/bin/python scripts/dev/run_mypy.py [mypy arguments...]
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


CACHE = Path('.mypy_cache') / f'{sys.version_info.major}.{sys.version_info.minor}'

#: file name -> (mtime, size), of the cache a running mypy is not writing
Snapshot = dict[str, tuple[int, int]]


def _idle_snapshot(folder: Path) -> Snapshot | None:
    """The files of a cache no mypy has open, else None: SQLite keeps ``-wal``, ``-shm`` or ``-journal`` files beside
    a database in use (https://www.sqlite.org/tempfiles.html), and a copy without them would be torn."""
    try:
        files = {p.name: p.stat() for p in folder.iterdir()}
    except OSError:
        return None
    if not files or any(name.endswith(('-wal', '-shm', '-journal')) for name in files):
        return None
    return {name: (stat.st_mtime_ns, stat.st_size) for name, stat in files.items()}


def seed(root: Path, worktrees: list[Path]) -> Path | None:
    """Give ``root`` a copy of the newest idle cache of ``worktrees``; the worktree it came from, or None."""
    found = [
        (max(mtime for mtime, _ in snapshot.values()), tree, snapshot)
        for tree in worktrees
        if tree != root and (snapshot := _idle_snapshot(tree / CACHE)) is not None
    ]
    for _, tree, snapshot in sorted(found, key=lambda item: item[0], reverse=True):
        part = root / CACHE.parent / f'seed.{os.getpid()}'
        try:
            shutil.copytree(tree / CACHE, part)
            # a mypy that started meanwhile may have changed a file already copied
            if _idle_snapshot(tree / CACHE) == snapshot:
                part.rename(root / CACHE)
                return tree
        except OSError:
            continue
        finally:
            shutil.rmtree(part, ignore_errors=True)
    return None


def _worktrees(root: Path) -> list[Path]:
    listed = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'worktree', 'list', '--porcelain', '-z'],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [
        Path(field.removeprefix('worktree '))
        for field in listed.split('\0')
        if field.startswith('worktree ')
    ]


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    if not env.get('MYPY_CACHE_DIR') and not (root / CACHE).is_dir():
        source = seed(root, _worktrees(root))
        if source is None:
            env.setdefault('MYPY_NUM_WORKERS', 'auto')
        else:
            print(f'run_mypy: started from the cache of {source.name}', file=sys.stderr)
    os.chdir(root)
    os.execve(  # nosec B606  this interpreter, no shell
        sys.executable, [sys.executable, '-m', 'mypy', *sys.argv[1:]], env
    )


if __name__ == '__main__':
    main()

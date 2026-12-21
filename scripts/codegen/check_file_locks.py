#!/usr/bin/env python3
"""Pre-commit guard: no file lock guards cross-process state.

``api`` runs many uvicorn workers and worker containers on one shared volume. A file lock
(``fcntl.flock``/``lockf``, the ``exclusive_start_lock`` / ``exclusive_file_lock`` helpers, the
``filelock`` and ``portalocker`` packages) does not survive a second host, tells a dead holder
from a live one only by luck, and blocks a worker's thread. The cross-process claim is the fenced
claim of a ``jobs`` row (``src/db/repos/jobs.py``) or a Postgres advisory lock
(``src/config/advisory_locks.py``).

Counts, per tracked ``.py`` file under ``src scripts export docker``, the calls of those
functions and the imports of those packages (read with ``ast``, so a docstring that names one
does not count). Any use fails: there is no baseline.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan


REPO_ROOT = Path(__file__).resolve().parents[2]

SCOPE = ('src/', 'scripts/', 'export/', 'docker/')
LOCK_HELPERS = frozenset({'exclusive_start_lock', 'exclusive_file_lock'})
FCNTL_CALLS = frozenset({'flock', 'lockf'})
LOCK_PACKAGES = frozenset({'filelock', 'portalocker'})


def _uses(tree: ast.AST) -> int:
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', '')
            owner = func.value if isinstance(func, ast.Attribute) else None
            if name in LOCK_HELPERS or (
                name in FCNTL_CALLS and isinstance(owner, ast.Name) and owner.id == 'fcntl'
            ):
                count += 1
        elif isinstance(node, ast.Import):
            count += sum(1 for a in node.names if a.name.split('.')[0] in LOCK_PACKAGES)
        elif (
            isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in LOCK_PACKAGES
        ):
            count += 1
    return count


def _uses_in(source: str, rel: str) -> int:
    tree = ast.parse(source, filename=rel)
    named = _ast_scan.may_name(source, LOCK_HELPERS | FCNTL_CALLS | LOCK_PACKAGES)
    return _uses(tree) if named else 0


def scan(repo_root: Path, files: list[str] | None = None) -> tuple[dict[str, int], list[str]]:
    """Return ``({path: uses}, unreadable files)``."""
    found: dict[str, int] = {}
    broken: list[str] = []
    rels = [
        rel
        for rel in (files if files is not None else _ast_scan.tracked_files(repo_root))
        if rel.endswith('.py') and rel.startswith(SCOPE)
    ]
    for rel, n in _ast_scan.scan_sources(repo_root, rels, _uses_in):
        if n is None:
            broken.append(rel)
        elif n:
            found[rel] = n
    return found, broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    found, broken = scan(args.root)
    errors = [f'{rel}: cannot be parsed, so its lock uses are unchecked' for rel in broken]
    errors += [f'{rel}: {uses} file-lock use(s)' for rel, uses in sorted(found.items())]
    if errors:
        sys.stderr.write(
            'ERROR: file lock found. Cross-process state is claimed with the fenced claim of a '
            'jobs row or a Postgres advisory lock, never a file lock.\n'
        )
        for e in errors:
            sys.stderr.write(f'  {e}\n')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
